//! GTA 6 trick (`DS_GTA_RENDER_SIZE=<w>x<h>`, off without it): the size the 3D scene is rendered at.
//!
//! The title (PPSA38500 v01.002.001) takes every scene size from two pairs of globals, which
//! eboot+0x64fe0a0 sets when the display mode is set, before any target is made: the render size
//! (eboot+0xd6fabb0) and the size its temporal pass gives out (eboot+0xd6ff360). It asks the upscaler
//! object for both: the output (3840x2160) times two scales, +0x90 (held to 0.2..=1 by eboot+0x62eade0)
//! and +0x94 (eboot+0x62eae30). On a base PS5 eboot+0x62eadc0 puts one constant, 2/3, in both, and
//! no other writer was found: 2560x1440, no dynamic resolution. The switch makes that function store the
//! scales of the size asked for.
//!
//! `<w>x<h>` sets both sizes: the title's own path, smaller, its last upscale to 3840x2160 doing more.
//! `<w>x<h>/<W>x<H>` (experiment) renders at the first and has the temporal pass give out the second:
//! the title then takes its effect "TAA2U" instead of "TAA2", which a base PS5 does not use.
//! Sizes have the output's shape (16:9). Applied by
//! `platform/unix/loader_hooks.rs`; in translated code (native arm64) `scales_set` does the same.

/// The output the title scales from.
const OUTPUT: (u32, u32) = (3840, 2160);
/// The function that sets the scales, and its replacement's fixed bytes around the two scales:
/// `mov rax, imm64; mov [rdi + 0x90], rax; ret`.
const SET: (usize, &[u8]) = (
    0x62eadc0,
    &[0xC4, 0xE2, 0x79, 0x18, 0x05, 0x23, 0x0C, 0x99, 0x03, 0xC5, 0xF8, 0x13, 0x87, 0x90, 0, 0, 0, 0xC3, 0xCC],
);
/// What reads the scales, and the 2/3 the function loads.
const AROUND: [(usize, &[u8]); 3] = [
    (0x62eade0, &[0xC5, 0xFA, 0x10, 0x87, 0x90, 0, 0, 0]),
    (0x62eae30, &[0xC5, 0xFA, 0x10, 0x8F, 0x94, 0, 0, 0]),
    (0x9c7b9ec, &[0xAB, 0xAA, 0x2A, 0x3F]),
];

/// The scale that gives exactly `w`x`h` in the title's arithmetic (a single-precision product, cut off).
fn scale((w, h): (u32, u32)) -> Option<f32> {
    let near = (w as f32 / OUTPUT.0 as f32).to_bits();
    (near.saturating_sub(4)..=near + 4).map(f32::from_bits).find(|s| {
        (0.2..=1.0).contains(s) && (s * OUTPUT.0 as f32) as u32 == w && (s * OUTPUT.1 as f32) as u32 == h
    })
}

/// The two scales (render, temporal pass's output) of the switch's value.
fn scales(value: &str) -> Option<(f32, f32)> {
    let size = |s: &str| {
        let (w, h) = s.trim().split_once('x')?;
        scale((w.parse().ok()?, h.parse().ok()?))
    };
    let (render, out) = match value.split_once('/') {
        Some((r, o)) => (size(r)?, size(o)?),
        None => (size(value)?, size(value)?),
    };
    (render <= out).then_some((render, out))
}

/// Edits the executable's image if it is the one described: whether it did.
fn edit(image: &mut [u8], (render, out): (f32, f32)) -> bool {
    let is = |at: usize, b: &[u8]| image.get(at..at + b.len()) == Some(b);
    if !is(SET.0, SET.1) || !AROUND.iter().all(|&(at, b)| is(at, b)) {
        return false;
    }
    let code = &mut image[SET.0..SET.0 + 18];
    code[..2].copy_from_slice(&[0x48, 0xB8]);
    code[2..6].copy_from_slice(&render.to_le_bytes());
    code[6..10].copy_from_slice(&out.to_le_bytes());
    code[10..].copy_from_slice(&[0x48, 0x89, 0x87, 0x90, 0, 0, 0, 0xC3]);
    true
}

#[cfg(not(target_arch = "x86_64"))]
guest! {
/// eboot+0x62eadd1 in translated code (`cpu.patches`), after the title stored its scales in the
/// object rdi points to: the scales of the size asked for.
pub extern "sysv64" fn scales_set(regs: *const u64, _arg: u32) {
    static SCALES: std::sync::OnceLock<Option<(f32, f32)>> = std::sync::OnceLock::new();
    let wanted = SCALES.get_or_init(|| {
        let value = std::env::var("DS_GTA_RENDER_SIZE").ok().filter(|v| !matches!(v.trim(), "" | "0"))?;
        let s = scales(value.trim());
        match s {
            Some(s) => crate::info!("GTA render size: {value} of a 3840x2160 output, scales {} and {} instead of 2/3 (DS_GTA_RENDER_SIZE)", s.0, s.1),
            None => crate::warn!("GTA render size: DS_GTA_RENDER_SIZE={value} is not a size it can take: left as it is"),
        }
        s
    });
    if let Some((render, out)) = *wanted {
        let at = ::platform::guestspace::host(unsafe { *regs.add(7) } + 0x90) as *mut f32;
        unsafe {
            at.write_unaligned(render);
            at.add(1).write_unaligned(out);
        }
    }
}
}

pub fn apply(image: &mut [u8]) {
    let Ok(value) = std::env::var("DS_GTA_RENDER_SIZE") else {
        return;
    };
    let value = value.trim();
    if value.is_empty() || value == "0" {
        return;
    }
    let Some(s) = scales(value) else {
        crate::warn!("GTA render size: DS_GTA_RENDER_SIZE={value} is not a 16:9 size from 768x432 to 3840x2160 (or <render>/<temporal output>, the second not smaller): left as it is");
        return;
    };
    if edit(image, s) {
        crate::info!("GTA render size (eboot+0x62eadc0): {value} of a 3840x2160 output, scales {} and {} instead of 2/3 (DS_GTA_RENDER_SIZE)", s.0, s.1);
    } else {
        crate::warn!("GTA render size: the code at eboot+0x62eadc0 is not the one known: DS_GTA_RENDER_SIZE={value} not applied");
    }
}

#[test]
fn sizes_come_out_exactly_in_the_titles_arithmetic() {
    for (w, h) in [(1280, 720), (1600, 900), (1792, 1008), (1920, 1080), (2048, 1152), (2240, 1260), (2560, 1440), (3840, 2160)] {
        let s = scale((w, h)).unwrap();
        assert_eq!(((s * 3840.0) as u32, (s * 2160.0) as u32), (w, h));
    }
    assert_eq!(scales("1920x1080"), Some((0.5, 0.5)));
    assert_eq!(scales("1920x1080/3840x2160"), Some((0.5, 1.0)));
    for bad in ["", "1920", "1920x1200", "640x360", "5120x2880", "2560x1440/1920x1080", "1920x1080/", "ax1080"] {
        assert_eq!(scales(bad), None, "{bad}");
    }
}

#[test]
fn only_the_described_code_is_edited() {
    let mut image = vec![0u8; 0x9c7b9f0];
    for (at, b) in AROUND {
        image[at..at + b.len()].copy_from_slice(b);
    }
    assert!(!edit(&mut image, (0.5, 0.5)) && !edit(&mut [], (0.5, 0.5)), "another executable is left alone");
    image[SET.0..SET.0 + SET.1.len()].copy_from_slice(SET.1);
    assert!(edit(&mut image, (0.5, 0.75)));
    let code = [0x48, 0xB8, 0, 0, 0, 0x3F, 0, 0, 0x40, 0x3F, 0x48, 0x89, 0x87, 0x90, 0, 0, 0, 0xC3, 0xCC];
    assert_eq!(image[SET.0..SET.0 + code.len()], code);
    assert!(!edit(&mut image, (0.5, 0.5)), "once");
}
