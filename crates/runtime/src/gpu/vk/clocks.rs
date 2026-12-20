//! Steady clocks of an AMD card while a game runs (`tune gpu_clock`, Linux).
//!
//! The card's power management sets the clock by how much work it sees. A title whose batches
//! depend on each other leaves it idle for moments all through a frame, and GTA VI's gameplay ran at
//! 1,520 MHz and 70 W on a card that boosts to 3,100, 85% "busy" (RX 9070 XT, 2026-12-18): every
//! batch another queue or the command processor waits for took twice as long as it needs to.
//!
//! The kernel driver lets a process ask for a steady power state with a context of its own
//! (AMDGPU_CTX_OP_SET_STABLE_PSTATE, what profilers use). It needs no rights, changes no system
//! setting file, and ends with the context: at exit, also after a crash. The driver then goes back to
//! `auto`, so a card whose level somebody set (`power_dpm_force_performance_level`: LACT, CoreCtrl)
//! is left alone. One context of a card at a time: another program's (EBUSY) leaves this one without.

use std::os::fd::{AsRawFd, OwnedFd};
use std::sync::atomic::{AtomicU64, Ordering};

/// `drm_amdgpu_ctx`, as it goes in: (op, flags, context, priority); the context made comes back in the
/// first word.
type CtxArgs = [u32; 4];
/// DRM_IOCTL_AMDGPU_CTX: _IOWR('d', DRM_COMMAND_BASE + 2, union drm_amdgpu_ctx).
const IOCTL_CTX: libc::c_ulong = 3 << 30 | (std::mem::size_of::<CtxArgs>() as libc::c_ulong) << 16 | (b'd' as libc::c_ulong) << 8 | 0x42;
const OP_ALLOC: u32 = 1;
const OP_SET_STABLE_PSTATE: u32 = 6;

/// The context that holds the power state, and the state.
static HELD: parking_lot::Mutex<Option<(OwnedFd, u32)>> = parking_lot::Mutex::new(None);
/// The state last asked for (asked once: a refusal is not repeated).
static ASKED: AtomicU64 = AtomicU64::new(0);

fn call(fd: &OwnedFd, mut args: CtxArgs) -> std::io::Result<CtxArgs> {
    // SAFETY: the ioctl reads and writes the 16 bytes of `args`.
    match unsafe { libc::ioctl(fd.as_raw_fd(), IOCTL_CTX, args.as_mut_ptr()) } {
        0 => Ok(args),
        _ => Err(std::io::Error::last_os_error()),
    }
}

/// The render node of the amdgpu card with the device id the renderer uses, and the level its
/// clocks are at now (empty: not known).
fn node(device_id: u32) -> Option<(std::path::PathBuf, String)> {
    let read = |p: std::path::PathBuf| u32::from_str_radix(std::fs::read_to_string(p).ok()?.trim().trim_start_matches("0x"), 16).ok();
    std::fs::read_dir("/sys/class/drm").ok()?.flatten().find_map(|e| {
        let name = e.file_name().into_string().ok().filter(|n| n.starts_with("renderD"))?;
        let dev = e.path().join("device");
        (read(dev.join("vendor")) == Some(0x1002) && read(dev.join("device")) == Some(device_id)).then(|| {
            let level = std::fs::read_to_string(dev.join("power_dpm_force_performance_level")).unwrap_or_default();
            (std::path::Path::new("/dev/dri").join(name), level.trim().to_string())
        })
    })
}

fn ask(device_id: u32, state: u32) -> Result<OwnedFd, String> {
    let (path, level) = node(device_id).ok_or("no amdgpu render node of this card")?;
    if level != "auto" {
        return Err(format!("left alone, its performance level is `{level}`"));
    }
    let fd: OwnedFd = std::fs::File::options().read(true).write(true).open(&path).map_err(|e| format!("{}: {e}", path.display()))?.into();
    let ctx = call(&fd, [OP_ALLOC, 0, 0, 0]).map_err(|e| format!("no context: {e}"))?[0];
    call(&fd, [OP_SET_STABLE_PSTATE, state, ctx, 0]).map_err(|e| format!("refused: {e}"))?;
    Ok(fd)
}

const PEAK: u64 = 4;

/// `tune gpu_clock` 5: the card's own clock, and the peak state for `HOLD` seconds whenever it has
/// sunk. The peak state itself is a fixed clock under what the card reaches alone (RX 9070 XT:
/// 2,360 against 3,100-3,200 MHz), but let go from there it stays high for ~15 s (2026-12-19,
/// v159c), where a title with gaps between its batches otherwise leaves it at 1,500 MHz for good.
#[derive(Default)]
struct Kicks {
    /// Seconds in a row the clock was low with the card at work, seconds the peak state is still
    /// held, seconds until the next may begin.
    low: u32,
    hold: u32,
    rest: u32,
}

/// Under this clock a busy card counts as sunk, MHz.
const LOW: u64 = 2_000;
const HOLD: u32 = 2;
/// Between two kicks at least, seconds: a card that sinks again at once (heat, a power limit) is
/// held at peak a fifth of the time at most.
const REST: u32 = 8;
/// `tune gpu_clock` 6: the same, but the peak state is HELD: while GTA VI's boat is driven the
/// card's own clock sinks to 1,800-1,950 MHz and a kick's boost does not last (boat3: 24 kicks,
/// the mean clock no higher), while the held peak state gave 13.4-13.7 against 12.3-12.6 flips/s in
/// three pairs (boat5, 2026-12-19). At a view where the card keeps 3,100 MHz by itself nothing is
/// held. Every `HOLD_LONG` seconds it is let go for `REST_LONG`, to see what the card does alone.
const LOW_LONG: u64 = 2_300;
const HOLD_LONG: u32 = 45;
const REST_LONG: u32 = 5;

impl Kicks {
    /// One second on, with the clock and how busy the card is: whether the peak state is wanted.
    fn step(&mut self, mhz: u64, busy: u64, long: bool) -> bool {
        let (low, hold, rest) = if long { (LOW_LONG, HOLD_LONG, REST_LONG) } else { (LOW, HOLD, REST) };
        if self.hold > 0 {
            self.hold -= 1;
            if self.hold == 0 {
                self.rest = rest;
            }
            return self.hold > 0;
        }
        self.rest = self.rest.saturating_sub(1);
        self.low = if mhz < low && busy >= 50 { self.low + 1 } else { 0 };
        if self.low < 3 || self.rest > 0 {
            return false;
        }
        self.low = 0;
        self.hold = hold;
        KICKS.fetch_add(1, Ordering::Relaxed);
        true
    }
}

static KICKING: parking_lot::Mutex<Kicks> = parking_lot::Mutex::new(Kicks { low: 0, hold: 0, rest: 0 });
static KICKS: AtomicU64 = AtomicU64::new(0);
/// The peak state was refused: no more kicks in this run (asked again and again, each a warning).
static REFUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
/// The last reading of the clock, MHz, and of how busy the card is, percent (status).
static READ: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The card's clock (MHz) and how busy it is (percent), as the kernel driver reports them.
fn reading(device_id: u32) -> Option<(u64, u64)> {
    static AT: std::sync::OnceLock<Option<(std::path::PathBuf, std::path::PathBuf)>> = std::sync::OnceLock::new();
    let (clock, busy) = AT
        .get_or_init(|| {
            let dev = std::path::Path::new("/sys/class/drm").join(node(device_id)?.0.file_name()?).join("device");
            let clock = std::fs::read_dir(dev.join("hwmon")).ok()?.flatten().map(|e| e.path().join("freq1_input")).find(|p| p.exists())?;
            Some((clock, dev.join("gpu_busy_percent")))
        })
        .as_ref()?;
    let read = |p: &std::path::Path| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let r = (read(clock)? / 1_000_000, read(busy)?);
    READ[0].store(r.0, Ordering::Relaxed);
    READ[1].store(r.1, Ordering::Relaxed);
    Some(r)
}

/// The status line: the clock as last read and the kicks so far ("" before the first reading).
pub fn status() -> String {
    let [mhz, busy] = READ.each_ref().map(|v| v.load(Ordering::Relaxed));
    if mhz == 0 {
        return String::new();
    }
    format!(
        "    the card's clock (`tune gpu_clock` {}): {mhz} MHz, {busy} % busy at the last reading; {} kicks to its peak state{}\n",
        super::super::tune::gpu_clock(),
        KICKS.load(Ordering::Relaxed),
        if REFUSED.load(Ordering::Relaxed) { " (refused, no more in this run)" } else { "" }
    )
}

/// Follows `tune gpu_clock` (0: the card's own, 1: standard, 4: peak; AMDGPU_CTX_STABLE_PSTATE_*;
/// 5: its own, kicked to the peak when it sinks, `Kicks`; 6: its own, the peak held while it is
/// sunk); once a second.
pub fn follow() {
    let set = super::super::tune::gpu_clock();
    // (The clock is read in every mode, for the status.)
    let now = super::try_ctx().and_then(|c| {
        // SAFETY: a physical device of this instance.
        let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
        (props.vendor_id == 0x1002).then(|| reading(props.device_id)).flatten()
    });
    let want = match (set, now) {
        (5 | 6, Some((mhz, busy))) if !REFUSED.load(Ordering::Relaxed) => if KICKING.lock().step(mhz, busy, set == 6) { PEAK } else { 0 },
        (5 | 6, _) => 0,
        _ => {
            *KICKING.lock() = Kicks::default();
            set
        }
    };
    let quiet = set == 5 || set == 6;
    if ASKED.load(Ordering::Relaxed) == want {
        return;
    }
    // (Only looked for: `exec::enabled` sets the whole GPU up at its first call, and this is called
    // from the first second on. Made before the title's own first GPU work, the mirror takes in
    // all the title reads while it starts: Demon's Souls, 2,176 MiB at the first status, not 1,280.)
    let Some(c) = super::try_ctx() else { return };
    ASKED.store(want, Ordering::Relaxed);
    let mut held = HELD.lock();
    // (Closing the node frees the context, which puts the state before it back.)
    *held = None;
    if want == 0 {
        if !quiet {
            crate::info!("gpu clock: the card's own");
        }
        return;
    }
    // SAFETY: a physical device of this instance.
    let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    match (props.vendor_id == 0x1002).then(|| ask(props.device_id, want as u32)) {
        None => crate::warn!("gpu clock: only for AMD cards"),
        Some(Err(e)) => {
            crate::warn!("gpu clock: {e}");
            REFUSED.store(true, Ordering::Relaxed);
        }
        Some(Ok(fd)) => {
            if !quiet {
                crate::info!("gpu clock: steady state {want} asked for, until this run ends");
            }
            *held = Some((fd, want as u32));
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_ioctl_is_the_kernels() {
        assert_eq!(super::IOCTL_CTX, 0xC010_6442);
    }

    /// A busy card at a low clock is kicked after 3 s, for `HOLD` seconds, and not again within
    /// `REST`; one that is high or idle never.
    #[test]
    fn a_sunk_clock_is_kicked() {
        let mut k = super::Kicks::default();
        assert!(!(0..20).any(|_| k.step(3_100, 90, false) || k.step(500, 10, false)));
        let on: Vec<u32> = (0..24).map(|_| k.step(1_500, 75, false) as u32).collect();
        assert_eq!(on[..6], [0, 0, 1, 1, 0, 0]);
        let next = on[4..].iter().position(|&x| x == 1).unwrap() as u32;
        assert!((super::REST - 1..=super::REST + 1).contains(&next), "{next}");
    }

    /// `tune gpu_clock` 6 holds the peak state while the card's own clock is under it, lets go
    /// for a few seconds now and then, and leaves a card that keeps its boost alone.
    #[test]
    fn a_sunk_clock_is_held() {
        let mut k = super::Kicks::default();
        assert!(!(0..60).any(|_| k.step(3_100, 90, true) || k.step(1_900, 10, true)));
        let on: Vec<u32> = (0..120).map(|_| k.step(1_900, 85, true) as u32).collect();
        let held: u32 = on.iter().sum();
        assert!(held >= 90, "{held}");
        assert!(on[3..].iter().any(|&x| x == 0));
    }
}
