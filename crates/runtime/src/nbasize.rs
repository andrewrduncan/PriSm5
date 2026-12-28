//! NBA 2K27 trick (`DS_NBA_RENDER_SIZE=<w>x<h>`, off without it): the size its scene is rendered at.
//!
//! The title (PPSA35889) sets its display up once at its start (eboot+0xeb8048): it asks whether the
//! console saves power, takes 2560x1440 if so and 3840x2160 if not, and writes that size twice into
//! the settings it hands eboot+0xeba9a0: first its display buffers' (its menus and score line are drawn
//! at that size), then the scene's, which it scales to the first itself. `<w>x<h>` replaces the
//! scene's; `<w>x<h>/<W>x<H>` the display buffers' too.

/// The sizes of the switch's value: the scene's, and the display buffers' where given.
fn sizes(value: &str) -> Option<((u32, u32), Option<(u32, u32)>)> {
    let size = |s: &str| {
        let (w, h) = s.trim().split_once('x')?;
        let (w, h) = (w.parse().ok()?, h.parse().ok()?);
        ((320..=3840).contains(&w) && (180..=2160).contains(&h)).then_some((w, h))
    };
    match value.split_once('/') {
        Some((a, b)) => Some((size(a)?, Some(size(b)?))),
        None => Some((size(value)?, None)),
    }
}

guest! {
/// eboot+0xeb8091 in translated code (`cpu.patches`), before the title hands over the settings rbx
/// points to.
pub extern "sysv64" fn settings_made(regs: *const u64, _arg: u32) {
    let Some(value) = std::env::var("DS_NBA_RENDER_SIZE").ok().filter(|v| !matches!(v.trim(), "" | "0")) else { return };
    let at = ::platform::guestspace::host(unsafe { *regs.add(3) }) as *mut u32;
    let was: Vec<u32> = (0..4).map(|i| unsafe { at.add(i).read_unaligned() }).collect();
    let Some((scene, display)) = sizes(value.trim()) else {
        crate::warn!("NBA render size: DS_NBA_RENDER_SIZE={value} is not a size it can take: {}x{} left as it is", was[2], was[3]);
        return;
    };
    let display = display.unwrap_or((was[0], was[1]));
    for (i, v) in [display.0, display.1, scene.0, scene.1].into_iter().enumerate() {
        unsafe { at.add(i).write_unaligned(v) };
    }
    crate::info!("NBA render size: {}x{} on {}x{} instead of {}x{} on {}x{} (DS_NBA_RENDER_SIZE)", scene.0, scene.1, display.0, display.1, was[2], was[3], was[0], was[1]);
}
}

#[test]
fn sizes_are_read() {
    assert_eq!(sizes("1920x1080"), Some(((1920, 1080), None)));
    assert_eq!(sizes("1706x960/2560x1440"), Some(((1706, 960), Some((2560, 1440)))));
    for bad in ["", "1920", "0x0", "1920x", "9000x5000", "1920x1080/"] {
        assert_eq!(sizes(bad), None, "{bad}");
    }
}
