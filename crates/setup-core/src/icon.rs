//! A game's icon (its `sce_sys/icon0.png`, 512x512 on PS5) as each system's icon file: macOS's
//! `.icns` (the PNG itself as the entry of its size), Windows' `.ico` (a PNG entry of at most
//! 256x256, the icon halved until it fits), Linux's PNG as it is (its size read for the icon
//! theme's folder). Only what installs need: 8-bit RGB and RGBA PNGs without interlacing are
//! decoded; others go into the files as they are.

/// A PNG's width and height (its IHDR), when it is one.
pub fn png_size(png: &[u8]) -> Option<(u32, u32)> {
    if png.len() < 24 || &png[..8] != b"\x89PNG\r\n\x1a\n" || &png[12..16] != b"IHDR" {
        return None;
    }
    Some((u32::from_be_bytes(png[16..20].try_into().ok()?), u32::from_be_bytes(png[20..24].try_into().ok()?)))
}

/// The `.icns` file of a PNG icon: one entry of the PNG's size (`icp4` 16 to `ic10` 1024), the
/// PNG's bytes as they are (macOS reads PNG entries since 10.7). None for another size.
pub fn icns(png: &[u8]) -> Option<Vec<u8>> {
    let kind: &[u8; 4] = match png_size(png)? {
        (16, 16) => b"icp4",
        (32, 32) => b"icp5",
        (64, 64) => b"icp6",
        (128, 128) => b"ic07",
        (256, 256) => b"ic08",
        (512, 512) => b"ic09",
        (1024, 1024) => b"ic10",
        _ => return None,
    };
    let entry = 8 + png.len();
    let mut out = Vec::with_capacity(8 + entry);
    out.extend_from_slice(b"icns");
    out.extend_from_slice(&((8 + entry) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(&(entry as u32).to_be_bytes());
    out.extend_from_slice(png);
    Some(out)
}

/// An 8-bit RGBA image.
pub struct Rgba {
    pub w: u32,
    pub h: u32,
    pub px: Vec<u8>,
}

/// Decodes an 8-bit RGB or RGBA PNG without interlacing (None for anything else).
pub fn decode(png: &[u8]) -> Option<Rgba> {
    let (w, h) = png_size(png)?;
    let header = png.get(24..29)?;
    let (depth, color, interlace) = (header[0], header[1], header[4]);
    let channels = match color {
        2 => 3,
        6 => 4,
        _ => return None,
    };
    if depth != 8 || interlace != 0 || w == 0 || h == 0 || w > 8192 || h > 8192 {
        return None;
    }
    let mut idat = Vec::new();
    let mut p = 8;
    while p + 12 <= png.len() {
        let len = u32::from_be_bytes(png[p..p + 4].try_into().ok()?) as usize;
        let kind = &png[p + 4..p + 8];
        let data = png.get(p + 8..p + 8 + len)?;
        if kind == b"IDAT" {
            idat.extend_from_slice(data);
        } else if kind == b"IEND" {
            break;
        }
        p += 12 + len;
    }
    let stride = w as usize * channels;
    let expected = (stride + 1) * h as usize;
    let raw = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(&idat, expected).ok()?;
    if raw.len() != expected {
        return None;
    }
    let mut cur = vec![0u8; stride];
    let mut prev = vec![0u8; stride];
    let mut px = Vec::with_capacity(w as usize * h as usize * 4);
    for y in 0..h as usize {
        let row = &raw[y * (stride + 1)..(y + 1) * (stride + 1)];
        let filter = row[0];
        for i in 0..stride {
            let x = row[i + 1];
            let a = if i >= channels { cur[i - channels] } else { 0 };
            let b = prev[i];
            let c = if i >= channels { prev[i - channels] } else { 0 };
            cur[i] = match filter {
                0 => x,
                1 => x.wrapping_add(a),
                2 => x.wrapping_add(b),
                3 => x.wrapping_add(((a as u16 + b as u16) / 2) as u8),
                4 => {
                    let (pa, pb, pc) = ((b as i16 - c as i16).abs(), (a as i16 - c as i16).abs(), (a as i16 + b as i16 - 2 * c as i16).abs());
                    x.wrapping_add(if pa <= pb && pa <= pc { a } else if pb <= pc { b } else { c })
                }
                _ => return None,
            };
        }
        for p in cur.chunks(channels) {
            px.extend_from_slice(&p[..3]);
            px.push(if channels == 4 { p[3] } else { 255 });
        }
        std::mem::swap(&mut cur, &mut prev);
    }
    Some(Rgba { w, h, px })
}

/// The image halved (2x2 boxes averaged).
pub fn halve(img: &Rgba) -> Rgba {
    let (w, h) = ((img.w / 2).max(1), (img.h / 2).max(1));
    let mut px = Vec::with_capacity((w * h * 4) as usize);
    let at = |x: u32, y: u32, c: usize| img.px[((y.min(img.h - 1) * img.w + x.min(img.w - 1)) * 4) as usize + c] as u32;
    for y in 0..h {
        for x in 0..w {
            for c in 0..4 {
                px.push(((at(2 * x, 2 * y, c) + at(2 * x + 1, 2 * y, c) + at(2 * x, 2 * y + 1, c) + at(2 * x + 1, 2 * y + 1, c) + 2) / 4) as u8);
            }
        }
    }
    Rgba { w, h, px }
}

/// The `.ico` file of a PNG icon: one PNG entry of at most 256x256 (the icon halved until it
/// fits; one that cannot be decoded goes in as it is).
pub fn ico(png: &[u8]) -> Option<Vec<u8>> {
    let (mut w, mut h) = png_size(png)?;
    let mut data = png.to_vec();
    if w > 256 || h > 256 {
        if let Some(mut img) = decode(png) {
            while img.w > 256 || img.h > 256 {
                img = halve(&img);
            }
            (w, h) = (img.w, img.h);
            data = crate::png::rgba(img.w, img.h, &img.px);
        }
    }
    let mut out = Vec::with_capacity(22 + data.len());
    out.extend_from_slice(&[0, 0, 1, 0, 1, 0]);
    // (A dimension of 256 is written as 0.)
    out.push(if w >= 256 { 0 } else { w as u8 });
    out.push(if h >= 256 { 0 } else { h as u8 });
    out.extend_from_slice(&[0, 0, 1, 0, 32, 0]);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(&22u32.to_le_bytes());
    out.extend_from_slice(&data);
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An RGB PNG with a gradient (the writer's rows are unfiltered).
    fn sample(w: u32, h: u32) -> Vec<u8> {
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                rgb.extend_from_slice(&[(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8]);
            }
        }
        crate::png::rgb(w, h, &rgb)
    }

    #[test]
    fn icns_holds_the_png() {
        let png = sample(512, 512);
        let f = icns(&png).unwrap();
        assert_eq!(&f[..4], b"icns");
        assert_eq!(u32::from_be_bytes(f[4..8].try_into().unwrap()) as usize, f.len());
        assert_eq!(&f[8..12], b"ic09");
        assert_eq!(&f[16..], &png[..]);
        assert!(icns(&sample(100, 50)).is_none());
    }

    #[test]
    fn truncated_header_is_rejected() {
        let png = sample(1, 1);
        for len in 0..29 {
            assert!(decode(&png[..len]).is_none());
        }
    }

    #[test]
    fn inflated_data_must_match_dimensions() {
        let mut png = sample(16, 16);
        png[16..20].copy_from_slice(&1u32.to_be_bytes());
        png[20..24].copy_from_slice(&1u32.to_be_bytes());
        assert!(decode(&png).is_none());
    }

    #[test]
    fn decodes_and_halves() {
        let img = decode(&sample(512, 512)).unwrap();
        assert_eq!((img.w, img.h), (512, 512));
        assert_eq!(&img.px[(10 * 512 + 20) * 4..][..4], &[20, 10, 30, 255]);
        let half = halve(&img);
        assert_eq!((half.w, half.h), (256, 256));
        // (Pixels (40..41, 20..21): red 40.5, green 20.5, blue 61 averaged, rounded.)
        assert_eq!(&half.px[(10 * 256 + 20) * 4..][..4], &[41, 21, 61, 255]);
    }

    #[test]
    fn ico_of_a_large_icon_is_256() {
        let f = ico(&sample(512, 512)).unwrap();
        assert_eq!(&f[..6], &[0, 0, 1, 0, 1, 0]);
        assert_eq!((f[6], f[7]), (0, 0));
        let png = &f[22..];
        assert_eq!(png_size(png), Some((256, 256)));
        assert_eq!(u32::from_le_bytes(f[14..18].try_into().unwrap()) as usize, png.len());
        let small = ico(&sample(48, 48)).unwrap();
        assert_eq!((small[6], small[7]), (48, 48));
    }
}
