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
        let why = if replay() { "no mirror" } else { "the device does not offer addresses asked for" };
        // (Recorded as this device's mode when it offers addresses, so that a preparation keys
        // as this start did; R3 2026-12-22: deleting the record refused every preparation.)
        if replay() {
            keep_resolved(None);
        }
        if asked() {
            crate::warn!("gpu: DS_FIXED_ADDRS: off ({why})");
        } else {
            crate::info!("gpu: programs load their addresses ({why})");
        }
        return;
    }
    let a = rdna::translate::FixedAddresses { zero: super::exec::zero_page_address(), table: super::pagetable::address(), mirror };
    if a.zero == 0 || a.table == 0 {
        keep_resolved(None);
        if asked() {
            crate::warn!("gpu: DS_FIXED_ADDRS: off (no page table)");
        } else {
            crate::info!("gpu: programs load their addresses (no page table)");
        }
        return;
    }
    apply(a, "");
    keep_resolved(Some(a));
}

/// The translator told the session's fixed addresses: the game's start ([`init`]) and a
/// preparation's ([`init_for_preparation`]) through this one function, so that both key their
/// programs alike (the addresses are in `Spec`'s hash).
fn apply(a: rdna::translate::FixedAddresses, from: &str) {
    crate::info!("gpu: programs hold the addresses of the zero page {:#x}, the page table {:#x} and the mirror {:#x}{from}", a.zero, a.table, a.mirror);
    rdna::translate::set_fixed_addresses(a);
}

/// Beside the kept opaque addresses, the device addresses a start resolved them to
/// (`fixed-addresses-<uuid>.resolved`), with the device and driver and the opaque ones they came
/// from: what a preparation translates with, as it makes no mirror of its own (ARCH-IR, VULKAN and
/// STEWARD 2026-12-22: the opaque addresses are replay tokens, not the addresses).
fn resolved_file() -> Option<PathBuf> {
    file().map(|f| f.with_extension("resolved"))
}

/// The device and driver a record holds for, beside the cache uuid in its name.
fn device_line() -> String {
    let id = super::hal::identity();
    let uuid: String = id.cache_uuid.iter().map(|b| format!("{b:02x}")).collect();
    format!("{} / driver {:x} / {uuid}", id.name, id.driver)
}

/// A start's address mode as recorded: programs hold these addresses, made from these tokens,
/// after `changes` starts in a row each recorded other addresses than the start before; or they
/// load their addresses (`Off`: the device offers addresses, this start had none).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    On { a: rdna::translate::FixedAddresses, tokens: [Opaque; 3], changes: u32 },
    Off,
}

/// Starts in a row with other addresses from which preparing stops: the driver gives other
/// addresses each start, and what is prepared names nothing the next start looks up (R3
/// 2026-12-22: up to two minutes of every Play spent for nothing). A start with the same
/// addresses as the one before ends it.
const UNSTABLE_CHANGES: u32 = 2;

fn resolved_text(m: Mode, device: &str) -> String {
    match m {
        Mode::On { a, tokens, changes } => {
            let t: Vec<String> = tokens.iter().map(|(m, b)| format!("{m:x}/{b:x}")).collect();
            format!("device {device}\nzero {:x}\ntable {:x}\nmirror {:x}\ntokens {}\nchanges {changes}\n", a.zero, a.table, a.mirror, t.join(" "))
        }
        Mode::Off => format!("device {device}\noff\n"),
    }
}

/// A record read strictly: every field there and well formed, or none.
fn parse_resolved(text: &str) -> Option<(String, Mode)> {
    let lines: Vec<&str> = text.lines().collect();
    if let [d, "off"] = lines[..] {
        return Some((d.strip_prefix("device ")?.to_string(), Mode::Off));
    }
    let (mut device, mut zero, mut table, mut mirror, mut tokens, mut changes) = (None, None, None, None, None, None);
    let hex = |v: &str| u64::from_str_radix(v, 16).ok();
    // (Six lines, each field once: a second one is no record, not the last one winning.)
    if lines.len() != 6 {
        return None;
    }
    for l in lines {
        let (k, v) = l.split_once(' ')?;
        match k {
            "device" => { if device.is_some() { return None; } device = Some(v.to_string()) }
            "zero" => { if zero.is_some() { return None; } zero = Some(hex(v)?) }
            "table" => { if table.is_some() { return None; } table = Some(hex(v)?) }
            "mirror" => { if mirror.is_some() { return None; } mirror = Some(hex(v)?) }
            "changes" => { if changes.is_some() { return None; } changes = Some(v.parse::<u32>().ok()?) }
            "tokens" => {
                if tokens.is_some() { return None; }
                let words: Vec<&str> = v.split(' ').collect();
                if words.len() != 3 {
                    return None;
                }
                let mut t = [(0, 0); 3];
                for (o, w) in t.iter_mut().zip(words) {
                    let (m, b) = w.split_once('/')?;
                    *o = (hex(m)?, hex(b)?);
                }
                tokens = Some(t);
            }
            _ => return None,
        }
    }
    let a = rdna::translate::FixedAddresses { zero: zero?, table: table?, mirror: mirror? };
    (a.zero != 0 && a.table != 0 && a.mirror != 0).then_some((device?, Mode::On { a, tokens: tokens?, changes: changes? }))
}

/// The record a start writes after `old` (the one before, if any): its mode, and for addresses,
/// how many starts in a row changed them (0 when they are the last start's, or nothing to compare).
fn next_record(old: Option<&str>, now: Option<(rdna::translate::FixedAddresses, [Opaque; 3])>, device: &str) -> String {
    let Some((a, tokens)) = now else { return resolved_text(Mode::Off, device) };
    let changes = match old.and_then(parse_resolved) {
        Some((d, Mode::On { a: oa, tokens: ot, changes })) if d == device => if oa == a && ot == tokens { 0 } else { changes.saturating_add(1) },
        _ => 0,
    };
    resolved_text(Mode::On { a, tokens, changes }, device)
}

/// The kept file read strictly (`parse` takes what it can for a start, which asks again; a
/// preparation takes nothing it cannot read whole): three lines of two hex words each.
fn parse_strict(text: &str) -> Option<[Opaque; 3]> {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() != 3 {
        return None;
    }
    let mut out = [(0, 0); 3];
    for (o, l) in out.iter_mut().zip(lines) {
        let w: Vec<&str> = l.split(' ').collect();
        if w.len() != 2 {
            return None;
        }
        *o = (u64::from_str_radix(w[0], 16).ok()?, u64::from_str_radix(w[1], 16).ok()?);
    }
    Some(out)
}

/// Why a preparation prepares nothing: the game is played first (no usable record), or the
/// driver gives other addresses each start ([`UNSTABLE_CHANGES`]).
#[derive(Debug, PartialEq)]
pub enum NotPrepared {
    PlayFirst(String),
    Unstable(u32),
}

impl std::fmt::Display for NotPrepared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            NotPrepared::PlayFirst(why) => f.write_str(why),
            NotPrepared::Unstable(n) => write!(f, "the graphics driver gave the game other fixed addresses at each of its last {n} starts: what is prepared would not be used"),
        }
    }
}

/// What a preparation takes from the kept file and the record (both texts) on `device`: the
/// record's addresses, when it is of this device and driver and of the tokens kept now (None:
/// the game's last start here loaded its addresses).
fn restore_from(kept: Option<&str>, resolved: Option<&str>, device: &str) -> Result<Option<rdna::translate::FixedAddresses>, NotPrepared> {
    let play_first = || NotPrepared::PlayFirst("the game has not started on this device and driver since its addresses were recorded: play it once first".into());
    let (on, mode) = parse_resolved(resolved.ok_or_else(play_first)?).ok_or_else(|| NotPrepared::PlayFirst("the record of the resolved fixed addresses cannot be read".into()))?;
    if on != device {
        return Err(NotPrepared::PlayFirst(format!("the resolved fixed addresses are of {on}, not {device}: play it once first")));
    }
    let Mode::On { a, tokens, changes } = mode else { return Ok(None) };
    if changes >= UNSTABLE_CHANGES {
        return Err(NotPrepared::Unstable(changes));
    }
    let kept = parse_strict(kept.ok_or_else(play_first)?).ok_or_else(|| NotPrepared::PlayFirst("the kept fixed addresses cannot be read".into()))?;
    if tokens != kept {
        return Err(NotPrepared::PlayFirst("the game's last start on this device was given other addresses than those recorded with them: play it once first".into()));
    }
    Ok(Some(a))
}

fn keep_resolved(a: Option<rdna::translate::FixedAddresses>) {
    let tokens = *KEPT.lock().get_or_insert([(0, 0); 3]);
    let Some(f) = resolved_file() else { return };
    // (Written only when it changed: its date tells the launcher the mode changed, `setup_core::
    // shaders::play_wants_preparing`, which also reads its `changes`.)
    let old = std::fs::read_to_string(&f).ok();
    let text = next_record(old.as_deref(), a.map(|a| (a, tokens)), &device_line());
    if old.as_deref() == Some(text.as_str()) {
        return;
    }
    let tmp = f.with_extension(format!("resolved.{}.tmp", std::process::id()));
    if let Err(e) = std::fs::write(&tmp, &text).and_then(|()| std::fs::rename(&tmp, &f)) {
        crate::warn!("gpu: fixed addresses: {}: {e}", f.display());
    }
}

/// [`init`] for a preparation (`compbench::precompile_all`), which makes no mirror, page table or
/// zero page of its own: the session's address mode as the game's next start will have it. Off
/// (`DS_FIXED_ADDRS=0`, or a device without capture and replay): programs load their addresses,
/// as the game's will. On: the addresses the game's last start resolved, when the opaque ones they
/// came from are still those kept. Err (nothing may be prepared: its keys would name nothing the
/// game looks up) when there is no such record: the game has not started on this device and
/// driver since, or a later start was given other addresses.
pub fn init_for_preparation() -> Result<(), NotPrepared> {
    let r = restore_for_preparation();
    if r.is_ok() {
        SETTLED.store(true, std::sync::atomic::Ordering::Release);
    }
    r
}

fn restore_for_preparation() -> Result<(), NotPrepared> {
    if !wanted() || std::env::var("DS_FIXED_ADDRS").is_ok_and(|v| v == "bench") {
        crate::info!("gpu: programs load their addresses (DS_FIXED_ADDRS), as the game's do");
        return Ok(());
    }
    if !replay() {
        crate::info!("gpu: programs load their addresses (the device does not offer addresses asked for), as the game's do");
        return Ok(());
    }
    let read = |f: Option<PathBuf>| f.and_then(|f| std::fs::read_to_string(f).ok());
    match restore_from(read(file()).as_deref(), read(resolved_file()).as_deref(), &device_line())? {
        Some(a) => apply(a, " (as the game's last start on this device resolved them)"),
        None => crate::info!("gpu: programs load their addresses, as the game's last start on this device did"),
    }
    Ok(())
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

    /// v0 = (s8 << 6) + v0; vcc_lo = s[4:7][0]; v1 = vcc_lo; s[0:3][v0] = v1 (`verify`'s fill
    /// kernel: a scalar load through a V# and a buffer store, so the addresses are in its code).
    const CB_FILL_CODE: [u32; 9] = [0xd746_0000, 0x0401_0c08, 0xf420_1a82, 0xfa00_0000, 0xbf8c_c07f, 0x7e02_026a, 0xe010_2000, 0x8000_0100, 0xbf81_0000];
    const DEVICE: &str = "AMD Radeon 8060S Graphics (RADV STRIX_HALO) / driver 6802004 / af8e72e870b804eed3004620025917c1";
    const A: rdna::translate::FixedAddresses = rdna::translate::FixedAddresses { zero: 0xffff_bfff_ffbc_0000, table: 0xffff_bfea_f300_0000, mirror: 0xffff_ffea_ffa0_0000 };
    // (A memory token of 0 is legitimate: the mirror's, on RADV.)
    // (Tokens apart from the addresses, so that one taken for the other fails, STEWARD 2026-12-22.)
    const TOKENS: [Opaque; 3] = [(0x1111_0000, 0x2222_0000), (0x3333_0000, 0x4444_0000), (0, 0x5555_0000)];

    #[test]
    fn a_preparation_takes_only_a_whole_record_of_this_device_and_tokens() {
        let kept = text(&TOKENS);
        let rec = next_record(None, Some((A, TOKENS)), DEVICE);
        assert_eq!(parse_resolved(&rec), Some((DEVICE.to_string(), Mode::On { a: A, tokens: TOKENS, changes: 0 })));
        assert_eq!(restore_from(Some(&kept), Some(&rec), DEVICE), Ok(Some(A)));
        // Missing either file: nothing.
        assert!(restore_from(None, Some(&rec), DEVICE).is_err());
        assert!(restore_from(Some(&kept), None, DEVICE).is_err());
        // Another device or driver.
        assert!(restore_from(Some(&kept), Some(&rec), &DEVICE.replace("6802004", "6802005")).is_err());
        // Stale: a later start was given other addresses (the kept tokens moved on).
        let mut moved = TOKENS;
        moved[1].1 += 0x1000;
        assert!(restore_from(Some(&text(&moved)), Some(&rec), DEVICE).is_err());
        // Malformed: a field missing, a word not hex, an address 0, a token cut short.
        assert!(restore_from(Some(&kept), Some(&rec.replace("table ffffbfeaf3000000\n", "")), DEVICE).is_err());
        assert!(restore_from(Some(&kept), Some(&rec.replace("zero ffffbfffffbc0000", "zero x")), DEVICE).is_err());
        assert!(restore_from(Some(&kept), Some(&rec.replace("mirror ffffffeaffa00000", "mirror 0")), DEVICE).is_err());
        assert!(restore_from(Some(&kept), Some(&rec.replace(" 0/55550000", " /55550000")), DEVICE).is_err());
        assert!(restore_from(Some(&kept.replace("0 55550000", "55550000")), Some(&rec), DEVICE).is_err());
        // A field twice, even with the same value, or a seventh line; a record without its count.
        assert!(restore_from(Some(&kept), Some(&format!("{rec}zero ffffbfffffbc0000\n")), DEVICE).is_err());
        assert!(restore_from(Some(&kept), Some(&rec.replace("table ffffbfeaf3000000", "zero ffffbfffffbc0000")), DEVICE).is_err());
        assert!(restore_from(Some(&kept), Some(&rec.replace("changes 0\n", "")), DEVICE).is_err());
        assert!(restore_from(Some(&kept.lines().take(2).map(|l| format!("{l}\n")).collect::<String>()), Some(&rec), DEVICE).is_err());
    }

    /// R3 2026-12-22, before default-on: a start without addresses on a device that offers them
    /// records that mode, which a preparation takes (programs load their addresses), every Play
    /// alike; a driver that gives other addresses each start stops preparing after two such
    /// starts in a row, and one start like the one before ends that.
    #[test]
    fn the_off_mode_is_recorded_and_changing_addresses_stop_preparing() {
        let kept = text(&TOKENS);
        let off = next_record(None, None, DEVICE);
        assert_eq!(off, format!("device {DEVICE}\noff\n"));
        assert_eq!(restore_from(None, Some(&off), DEVICE), Ok(None));
        assert_eq!(next_record(Some(&off), None, DEVICE), off, "the same text each start: no new date");
        assert!(restore_from(None, Some(&off), &DEVICE.replace("6802004", "6802005")).is_err());
        assert!(restore_from(None, Some(&format!("{off}off\n")), DEVICE).is_err());
        // Same addresses each start: the same text, 0 changes.
        let r0 = next_record(Some(&off), Some((A, TOKENS)), DEVICE);
        assert_eq!(next_record(Some(&r0), Some((A, TOKENS)), DEVICE), r0);
        // Other addresses each start: 1, then 2, and then nothing is prepared.
        let mut moved = TOKENS;
        moved[0].1 += 0x1000;
        let b = rdna::translate::FixedAddresses { zero: A.zero + 0x1_0000, ..A };
        let r1 = next_record(Some(&r0), Some((b, moved)), DEVICE);
        assert!(r1.ends_with("changes 1\n"));
        assert_eq!(restore_from(Some(&text(&moved)), Some(&r1), DEVICE), Ok(Some(b)));
        let r2 = next_record(Some(&r1), Some((A, TOKENS)), DEVICE);
        assert!(r2.ends_with("changes 2\n"));
        assert_eq!(restore_from(Some(&kept), Some(&r2), DEVICE), Err(NotPrepared::Unstable(2)));
        let r3 = next_record(Some(&r2), Some((b, moved)), DEVICE);
        assert_eq!(restore_from(Some(&text(&moved)), Some(&r3), DEVICE), Err(NotPrepared::Unstable(3)));
        // A start like the one before: prepared again.
        assert_eq!(restore_from(Some(&text(&moved)), Some(&next_record(Some(&r3), Some((b, moved)), DEVICE)), DEVICE), Ok(Some(b)));
        // Another device's record counts nothing.
        assert!(next_record(Some(&r2.replace("6802004", "6802005")), Some((A, TOKENS)), DEVICE).ends_with("changes 0\n"));
    }

    /// The game's start and a preparation, each in a process of its own (the translator's
    /// addresses are set once a process): the same spec hashes the same, and without the
    /// addresses (the bug of 2026-12-22) it does not.
    #[test]
    fn a_preparation_keys_programs_as_the_game_does() {
        const CHILD: &str = "PRISM5_TEST_FIXEDVA_PATH";
        let spec = || rdna::translate::Spec::from_words("s1 c 12 0 0 0 614c01e1 64,1,1 152 0 - - - - 1 0 0 - 0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0 - b0.0,b20.4,b20.4").unwrap();
        if let Ok(path) = std::env::var(CHILD) {
            match path.as_str() {
                // (`init_inner`'s end, its addresses resolved by the device.)
                "game" => apply(A, ""),
                "preparation" => apply(restore_from(Some(&text(&TOKENS)), Some(&next_record(None, Some((A, TOKENS)), DEVICE)), DEVICE).unwrap().unwrap(), " (restored)"),
                _ => {}
            }
            use std::hash::{Hash, Hasher};
            let mut h = std::collections::hash_map::DefaultHasher::new();
            spec().hash(&mut h);
            println!("spec-hash={:016x}", h.finish());
            // (And a program that reads memory through a V# translated: its SPIR-V's words.)
            let code = CB_FILL_CODE;
            let t = super::super::shaders::translate_code_unkept(&code, super::super::shaders::hash_words(&code), spec()).unwrap();
            println!("spirv-hash={:016x} key={:016x}", super::super::shaders::hash_words(&t.spirv()), t.key);
            return;
        }
        let hash = |path: &str| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args(["a_preparation_keys_programs_as_the_game_does", "--nocapture"]).env(CHILD, path);
            for key in env!("PRISM5_TRANSLATOR_SETTINGS").split(',') {
                cmd.env_remove(key);
            }
            let out = cmd.output().unwrap();
            let log = String::from_utf8_lossy(&out.stdout).into_owned();
            assert!(out.status.success(), "{path}: {log}");
            let find = |tag: &str| log.lines().find_map(|l| l.split_once(tag).map(|(_, h)| h.to_owned())).unwrap_or_else(|| panic!("{path}: {log}"));
            (find("spec-hash="), find("spirv-hash="))
        };
        let (game, preparation, none) = (hash("game"), hash("preparation"), hash("none"));
        assert_eq!(game, preparation, "the same key and the same SPIR-V words");
        assert_ne!(game.0, none.0);
        assert_ne!(game.1, none.1, "the program holds the addresses");
    }
}
