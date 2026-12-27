//! Diagnosis (`DS_AGE_PROGS`, `DS_AGE_BONES`): the age of data a program reads. Each command of
//! a listed program (compute, or a draw's NGG/ES program) is logged when it is recorded, when its
//! batch is submitted and when that batch has completed, each line with the flip number, the
//! log's clock and the translations of the listed bone matrices (3x4 floats, row-major: the
//! translation is the fourth float of each row) as guest memory holds them at that moment. With
//! the CPU's watchpoint hits on the same bones (they carry the flip and the same clock) the
//! values a reader took can be matched to the round that wrote them.
//!
//! `DS_AGE_PROGS=<hex>[,<hex>...]` programs; `DS_AGE_BONES=<hex>[,<hex>...]` bone matrix
//! addresses (at most 8); `DS_AGE_MAX=<n>` lines at most (default 3000).
//! `DS_AGE_RECS=<r>:<list>[;<r>:<list>...]`: records of resource `r` (48-byte matrices) whose
//! translations each line shows, read from that command's binding at the moment of the line
//! (`<list>`: indices, or `a-b/s` for every s-th from a to b): a buffer whose address moves
//! every flip (a simulation's output) is followed where a fixed bone address is not.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

fn hex_list(var: &str) -> Vec<u64> {
    std::env::var(var)
        .map(|v| v.split(',').filter_map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect())
        .unwrap_or_default()
}

fn progs() -> &'static [u64] {
    static P: OnceLock<Vec<u64>> = OnceLock::new();
    P.get_or_init(|| {
        init_gate();
        hex_list("DS_AGE_PROGS")
    })
}

fn bones() -> &'static [u64] {
    static B: OnceLock<Vec<u64>> = OnceLock::new();
    B.get_or_init(|| hex_list("DS_AGE_BONES").into_iter().take(8).collect())
}

/// Whether any program is listed (one load once set: called for every command).
#[inline]
pub fn on() -> bool {
    !progs().is_empty() && OPEN.load(Ordering::Relaxed)
}

/// `DS_AGE_WAIT=1`: no age lines until the control `age on` (`age off` stops them again), so a
/// start logs only the moment it is aimed at and the line limit isn't spent from boot.
static OPEN: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

/// At the program list's first reading: closed when `DS_AGE_WAIT=1`.
fn init_gate() {
    OPEN.store(!wait_of(std::env::var("DS_AGE_WAIT").ok().as_deref()), Ordering::Relaxed);
}

fn wait_of(v: Option<&str>) -> bool {
    v.map(str::trim) == Some("1")
}

/// The control `age on|off`.
pub fn set_open(on: bool) {
    OPEN.store(on, Ordering::Relaxed);
    crate::info!("age: lines {} at {}", if on { "on" } else { "off" }, stamp());
}

static LINES: AtomicU64 = AtomicU64::new(0);

fn room() -> bool {
    static MAX: OnceLock<u64> = OnceLock::new();
    LINES.fetch_add(1, Ordering::Relaxed) < *MAX.get_or_init(|| std::env::var("DS_AGE_MAX").ok().and_then(|v| v.parse().ok()).unwrap_or(3000))
}

/// The translation of the bone matrix at `a`, from its three rows' fourth floats.
pub fn translation(m: &[f32; 12]) -> [f32; 3] {
    [m[3], m[7], m[11]]
}

/// The listed bones' translations as guest memory holds them now.
fn values() -> String {
    let mut out = Vec::new();
    for &a in bones() {
        if !super::cp::guest_readable(a, 48) {
            out.push(format!("{a:#x}:-"));
            continue;
        }
        let mut m = [0f32; 12];
        for (k, v) in m.iter_mut().enumerate() {
            *v = f32::from_bits(unsafe { std::ptr::read_volatile(::platform::guestspace::host(a + 4 * k as u64) as *const u32) });
        }
        let t = translation(&m);
        // (The page's copy in the mirror, which the card binds where it reads through the
        // table: its state bits (1 valid, 2 armed, 8 host, 16 volatile, 32 GPU-written, 64
        // clean) and its upload batch.)
        out.push(format!("{a:#x}:({:.4},{:.4},{:.4})s{:02x}u{}", t[0], t[1], t[2], super::resident::state(a), super::resident::upload_seq(a)));
    }
    out.join(" ")
}

/// An upload batch `seq` of mirror pages submitted now: logged when it holds a listed bone's
/// page, with the bone's value as guest memory holds it at this moment (what the copy gets).
pub fn uploaded(pages: &[u64], seq: u64) {
    let hit: Vec<u64> = bones().iter().copied().filter(|&a| pages.iter().any(|&p| a & !0xfff == p & !0xfff)).collect();
    if !hit.is_empty() && room() {
        crate::info!("age: upload #{seq} of {} pages holds bones {:x?} at {} {}", pages.len(), hit, stamp(), values());
    }
}

fn stamp() -> String {
    format!("flip {} t {:.3}", super::FRAMES.load(Ordering::Relaxed), crate::log::elapsed_ms())
}

/// Whether `prog` is listed.
pub fn listed(prog: u64) -> bool {
    progs().contains(&prog)
}

/// `DS_AGE_RECS`: per resource, the record indices to show.
fn recs() -> &'static [(usize, Vec<u64>)] {
    static R: OnceLock<Vec<(usize, Vec<u64>)>> = OnceLock::new();
    R.get_or_init(|| parse_recs(&std::env::var("DS_AGE_RECS").unwrap_or_default()))
}

fn parse_recs(v: &str) -> Vec<(usize, Vec<u64>)> {
    let mut out = Vec::new();
    for part in v.split(';').filter(|x| !x.trim().is_empty()) {
        let Some((r, list)) = part.split_once(':') else { continue };
        let Ok(r) = r.trim().parse::<usize>() else { continue };
        let mut idx = Vec::new();
        for item in list.split(',') {
            let item = item.trim();
            let (range, step) = item.split_once('/').map_or((item, Some(1)), |(r, s)| (r, s.parse::<u64>().ok()));
            if let (Some((a, b)), Some(s)) = (range.split_once('-'), step) {
                let (Ok(a), Ok(b)) = (a.parse::<u64>(), b.parse::<u64>()) else { continue };
                idx.extend((a..=b).step_by(s.max(1) as usize));
            } else if let Ok(i) = item.parse() {
                idx.push(i);
            }
        }
        out.push((r, idx));
    }
    out
}

/// The `DS_AGE_RECS` resources' bases as tokens of a command's note (`rec<r>=<base>`).
fn rec_tokens(p: &super::shaders::Prepared) -> String {
    let mut out = String::new();
    for (r, _) in recs() {
        if let Some(super::shaders::Resolved::Buffer(v)) = p.resources.get(*r) {
            out.push_str(&format!(" rec{r}={:#x}", v.base));
        }
    }
    out
}

/// A note's `rec<r>=<base>` token as (r, base); the last of a note's resource list ends in ']'.
fn rec_token(t: &str) -> Option<(usize, u64)> {
    let (r, base) = t.strip_prefix("rec")?.trim_end_matches(']').split_once('=')?;
    Some((r.parse().ok()?, u64::from_str_radix(base.trim_start_matches("0x"), 16).ok()?))
}

/// The translations of the listed records of the bases named in `notes` (`rec_tokens`), as
/// guest memory holds them now.
fn rec_values(notes: &[String]) -> String {
    let mut out = Vec::new();
    for n in notes {
        for (r, base) in n.split_whitespace().filter_map(rec_token) {
            let Some((_, idx)) = recs().iter().find(|e| e.0 == r) else { continue };
            let vals: Vec<String> = idx
                .iter()
                .map(|&i| {
                    let a = base + 48 * i;
                    if !super::cp::guest_readable(a, 48) {
                        return format!("{i}:-");
                    }
                    let mut m = [0f32; 12];
                    for (k, v) in m.iter_mut().enumerate() {
                        *v = f32::from_bits(unsafe { std::ptr::read_volatile(::platform::guestspace::host(a + 4 * k as u64) as *const u32) });
                    }
                    let t = translation(&m);
                    format!("{i}:({:.4},{:.4},{:.4})", t[0], t[1], t[2])
                })
                .collect();
            out.push(format!("r{r}@{base:#x} {}", vals.join(" ")));
        }
    }
    if out.is_empty() { String::new() } else { format!(" records: {}", out.join(" | ")) }
}

/// The bone palettes among a command's resources: buffers of 48-byte records (3x4 floats),
/// as `base` and r/w.
pub fn palettes(p: &super::shaders::Prepared) -> String {
    let mut out = Vec::new();
    // (`DS_AGE_ALL=1`: every buffer, with its stride, and the first 72 dwords of each constant
    // block (a frame's time step and flags sit up to +0x10c there), and the contents of
    // buffers of at most 64 bytes.)
    static ALL: OnceLock<bool> = OnceLock::new();
    let all = *ALL.get_or_init(|| std::env::var("DS_AGE_ALL").ok().as_deref() == Some("1"));
    for (i, r) in p.resources.iter().enumerate() {
        let used = &p.tr.plan.resources[i];
        let rw = format!("{}{}", if used.read { "r" } else { "" }, if used.written { "w" } else { "" });
        match r {
            super::shaders::Resolved::Buffer(v) if v.stride == 48 && !all => out.push(format!("{i}:{:#x}{rw}", v.base)),
            super::shaders::Resolved::Buffer(v) if all => {
                let bytes = v.stride as u64 * v.num_records as u64;
                let words: Vec<String> = if bytes > 0 && bytes <= 64 {
                    (0..bytes / 4)
                        .filter(|k| super::cp::guest_readable(v.base + 4 * k, 4))
                        .map(|k| format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(v.base + 4 * k) as *const u32) }))
                        .collect()
                } else {
                    Vec::new()
                };
                let shown = if words.is_empty() { String::new() } else { format!("{{{}}}", words.join(" ")) };
                out.push(format!("{i}:{:#x}/{}x{}{rw}{shown}", v.base, v.stride, v.num_records));
            }
            super::shaders::Resolved::Global(a, _) if all => {
                let words: Vec<String> = (0..72u64)
                    .filter(|k| super::cp::guest_readable(a + 4 * k, 4))
                    .map(|k| format!("{:08x}", unsafe { std::ptr::read_volatile(::platform::guestspace::host(a + 4 * k) as *const u32) }))
                    .collect();
                out.push(format!("{i}:g{a:#x}{rw}{{{}}}", words.join(" ")));
            }
            _ => {}
        }
    }
    out.join(",") + &rec_tokens(p)
}

/// A command of program `prog` (`kind`: "cs" or "es") recorded on `queue`, reading the
/// palettes `pal` (`palettes`): logged with the bones' values, and its note returned for the
/// batch's submission and completion. None: not listed, or the line budget spent.
pub fn recorded(queue: &str, kind: &str, prog: u64, pal: &str) -> Option<String> {
    if !listed(prog) || !room() {
        return None;
    }
    let note = format!("{kind} {prog:#x} [{pal}] on {queue} (recorded {})", stamp());
    crate::info!("age: recorded {kind} {prog:#x} [{pal}] on {queue} at {} {}{}", stamp(), values(), rec_values(std::slice::from_ref(&note)));
    Some(note)
}

/// The title's submission number `n` (`gpu::SUBMITS`) of `buffers` command buffers to queue
/// `queue`, at the title's call (the commands of it are recorded later, in order).
pub fn title_submit(queue: u32, n: u64, buffers: usize) {
    if on() && room() {
        crate::info!("age: title submit #{n} queue {queue} ({buffers} buffers) at {}", stamp());
    }
}

/// A pacing call of the title (`name`) and what it returned (`values`): logged the first time
/// in each flip (no interpretation).
pub fn pacing(name: &'static str, values: impl FnOnce() -> String) {
    if !on() {
        return;
    }
    static LAST: parking_lot::Mutex<Vec<(&'static str, u64)>> = parking_lot::Mutex::new(Vec::new());
    let flip = super::FRAMES.load(Ordering::Relaxed);
    {
        let mut g = LAST.lock();
        match g.iter_mut().find(|e| e.0 == name) {
            Some(e) if e.1 == flip => return,
            Some(e) => e.1 = flip,
            None => g.push((name, flip)),
        }
    }
    if room() {
        crate::info!("age: title {name} {} at {}", values(), stamp());
    }
}

/// The batch holding `notes` submitted now.
pub fn submitted(queue: &str, notes: &[String]) {
    if room() {
        crate::info!("age: submitted on {queue} at {} {}: {}{}", stamp(), values(), notes.join("; "), rec_values(notes));
    }
}

/// The batch holding `notes` completed (run as its action, after the GPU finished it).
pub fn completed(queue: &str, notes: &[String]) {
    if room() {
        crate::info!("age: completed on {queue} at {} {}: {}{}", stamp(), values(), notes.join("; "), rec_values(notes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bones_translation_is_each_rows_fourth_float() {
        let m = [1.0, 0.0, 0.0, 5.5, 0.0, 1.0, 0.0, -2.25, 0.0, 0.0, 1.0, 130.0];
        assert_eq!(translation(&m), [5.5, -2.25, 130.0]);
    }

    #[test]
    fn record_lists_take_indices_and_strided_ranges() {
        assert_eq!(parse_recs("6:12;10:0-1000/347,5"), vec![(6, vec![12]), (10, vec![0, 347, 694, 5])]);
        assert_eq!(parse_recs(""), vec![]);
        // (A range without a step: every record; the list jt9k asked for.)
        assert_eq!(parse_recs("6:12,10406-10409;3:0-2"), vec![(6, vec![12, 10406, 10407, 10408, 10409]), (3, vec![0, 1, 2])]);
        assert_eq!(parse_recs("x:1;3:"), vec![(3, vec![])]);
    }

    #[test]
    fn a_notes_last_record_token_is_read_past_its_bracket() {
        let note = "es 0x803585b300 [6:0x20096b9170r,10:0x200a2b6470r rec6=0x20096b9170 rec10=0x200a2b6470] on gpu-gfx";
        let t: Vec<_> = note.split_whitespace().filter_map(rec_token).collect();
        assert_eq!(t, vec![(6, 0x20096b9170), (10, 0x200a2b6470)]);
    }

    #[test]
    fn the_wait_switch_is_only_one() {
        assert!(super::wait_of(Some("1")));
        assert!(super::wait_of(Some(" 1 ")));
        assert!(!super::wait_of(Some("0")));
        assert!(!super::wait_of(None));
    }
}
