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

/// Follows `tune gpu_clock` (0: the card's own, 1: standard, 4: peak; AMDGPU_CTX_STABLE_PSTATE_*);
/// once a second.
pub fn follow() {
    let want = super::super::tune::gpu_clock();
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
        crate::info!("gpu clock: the card's own");
        return;
    }
    // SAFETY: a physical device of this instance.
    let props = unsafe { c.instance.get_physical_device_properties(c.pdev) };
    match (props.vendor_id == 0x1002).then(|| ask(props.device_id, want as u32)) {
        None => crate::warn!("gpu clock: only for AMD cards"),
        Some(Err(e)) => crate::warn!("gpu clock: {e}"),
        Some(Ok(fd)) => {
            crate::info!("gpu clock: steady state {want} asked for, until this run ends");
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
}
