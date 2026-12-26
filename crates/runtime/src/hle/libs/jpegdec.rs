//! libSceJpegDec: JPEG streams decoded on the host (zune-jpeg). The parameter blocks, checks and
//! results are the console module's; its work memory only holds our handle. The stream is the title's:
//! it is copied once, so that a header read is the header decoded, and one that is broken gives the
//! console's error, tested with every cut and with bytes changed.

use crate::hle::Registry;
use crate::{reg, sysv};
use zune_jpeg::zune_core::{bytestream::ZCursor, colorspace::ColorSpace, options::DecoderOptions};

const fn err(n: u32) -> i32 {
    (0x8065_0000 | n) as i32
}
const INVALID_ADDR: i32 = err(1);
const INVALID_SIZE: i32 = err(2);
const INVALID_PARAM: i32 = err(3);
const INVALID_HANDLE: i32 = err(4);
const COEFFICIENT_MEMORY: i32 = err(5);
const TOO_WIDE: i32 = err(6);
const INVALID_DATA: i32 = err(0x10);
const UNSUPPORTED_COLOUR: i32 = err(0x11);
const DECODE_ERROR: i32 = err(0x12);

#[repr(C)]
#[derive(Clone, Copy)]
struct CreateParam {
    size: u32,
    /// 1: colour conversion for the usual samplings, 2: for all.
    attribute: u32,
    max_width: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ParseParam {
    jpeg: u64,
    jpeg_size: u32,
    mode: u16,
    down_scale: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DecodeParam {
    jpeg: u64,
    image: u64,
    coefficients: u64,
    jpeg_size: u32,
    image_size: u32,
    coefficients_size: u32,
    mode: u16,
    down_scale: u16,
    format: u16,
    alpha: u16,
    /// Bytes from row to row; 0: rows without a gap.
    pitch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct ImageInfo {
    width: u32,
    height: u32,
    /// 0 unknown, 1 YCbCr, 2 grey.
    colour_space: u16,
    components: u16,
    ids: [u8; 4],
    sampling: [u8; 4],
    coefficients_size: u32,
    attribute: u32,
    out_width: u32,
    out_height: u32,
}

/// What a handle points at: the first 32-byte step inside the work memory.
#[repr(C)]
#[derive(Clone, Copy)]
struct Context {
    this: u64,
    max_width: u32,
}

const _: () = assert!(size_of::<CreateParam>() == 0xC && size_of::<ParseParam>() == 0x10);
const _: () = assert!(size_of::<DecodeParam>() == 0x30 && size_of::<ImageInfo>() == 0x24);

/// A guest range the title may read: mapped memory or a thread's stack.
fn ok(a: u64, n: u64) -> bool {
    a >= 0x10000 && (crate::mem::readable(a, n) || crate::thread::on_guest_stack(a, n))
}

/// The same for a range written here.
fn ok_out(a: u64, n: u64) -> bool {
    a >= 0x10000 && (crate::mem::writable(a, n) || crate::thread::on_guest_stack(a, n))
}

/// The block at `a`, or None for an address that holds none.
unsafe fn read<T: Copy>(a: u64) -> Option<T> {
    ok(a, size_of::<T>() as u64).then(|| std::ptr::read_unaligned(::platform::guestspace::host(a) as *const T))
}

/// The work memory a decoder of these parameters asks for.
fn work_size(p: &CreateParam) -> Result<u32, i32> {
    if p.size as usize != size_of::<CreateParam>() {
        return Err(INVALID_SIZE);
    }
    if !matches!(p.attribute, 1 | 2) || !(1..=65535).contains(&p.max_width) {
        return Err(INVALID_PARAM);
    }
    Ok(29536 + (p.max_width.next_multiple_of(32) + 16) * if p.attribute == 1 { 54 } else { 166 })
}

fn scale_ok(mode: u16, down_scale: u16) -> bool {
    mode <= 1 && matches!(down_scale, 1 | 2 | 4 | 8)
}

/// The image a stream's frame header describes. None: no such header before the first scan.
fn parse(b: &[u8], down_scale: u16) -> Option<ImageInfo> {
    if !b.starts_with(&[0xff, 0xd8]) {
        return None;
    }
    let (mut at, mut jfif) = (2, false);
    loop {
        if *b.get(at)? != 0xff {
            return None;
        }
        let marker = *b.get(at + 1)?;
        match marker {
            // (Fill bytes, and markers without a segment.)
            0xff => {
                at += 1;
                continue;
            }
            0x01 | 0xd0..=0xd8 => {
                at += 2;
                continue;
            }
            0xd9 | 0xda => return None,
            _ => {}
        }
        let len = u16::from_be_bytes([*b.get(at + 2)?, *b.get(at + 3)?]) as usize;
        let seg = b.get(at + 4..at + 2 + len.max(2))?;
        jfif |= marker == 0xe0;
        // SOF0 to SOF2: baseline, extended, progressive.
        if matches!(marker, 0xc0..=0xc2) {
            return frame(seg, marker == 0xc2, jfif, down_scale as u32);
        }
        at += 2 + len.max(2);
    }
}

fn frame(seg: &[u8], progressive: bool, jfif: bool, scale: u32) -> Option<ImageInfo> {
    let n = *seg.get(5)? as usize;
    let parts = seg.get(6..6 + 3 * n)?;
    let (h, w) = (u16::from_be_bytes([seg[1], seg[2]]) as u32, u16::from_be_bytes([seg[3], seg[4]]) as u32);
    if w == 0 || h == 0 || !(1..=4).contains(&n) {
        return None;
    }
    let mut i = ImageInfo { width: w, height: h, components: n as u16, out_width: w.div_ceil(scale), out_height: h.div_ceil(scale), ..Default::default() };
    // The largest sampling of each direction, and the 8x8 blocks of one unit of all components.
    let (mut hm, mut vm, mut blocks) = (1, 1, 0);
    for (c, p) in parts.chunks_exact(3).enumerate() {
        (i.ids[c], i.sampling[c]) = (p[0], p[1]);
        let (ch, cv) = if n == 1 { (1, 1) } else { (p[1] as u32 >> 4, p[1] as u32 & 15) };
        if ch == 0 || cv == 0 {
            return None;
        }
        (hm, vm, blocks) = (hm.max(ch), vm.max(cv), blocks + ch * cv);
    }
    if n == 1 {
        (i.colour_space, i.attribute) = (2, 1);
    } else if n == 3 && (jfif || i.ids[..3] == [1, 2, 3]) {
        (i.colour_space, i.attribute) = (1, if 12 / hm * blocks < 37 { 1 } else { 2 });
    }
    if progressive {
        let units = w.div_ceil(8 * hm) as u64 * h.div_ceil(8 * vm) as u64;
        i.coefficients_size = u32::try_from(units * blocks as u64 * 128 + 64).ok()?;
    }
    Some(i)
}

/// Bytes of a pixel in `format`: 0 RGBA, 1 BGRA, 11 one byte of luma.
fn texel(format: u16) -> Option<u32> {
    match format {
        0 | 1 => Some(4),
        11 => Some(1),
        _ => None,
    }
}

/// The bytes from row to row, once the image fits the memory given.
fn fit(i: &ImageInfo, p: &DecodeParam, texel: u32, max_width: u32) -> Result<u64, i32> {
    if i.coefficients_size != 0 && (p.coefficients == 0 || p.coefficients_size < i.coefficients_size) {
        return Err(COEFFICIENT_MEMORY);
    }
    if i.colour_space == 0 {
        return Err(UNSUPPORTED_COLOUR);
    }
    let row = i.out_width as u64 * texel as u64;
    let pitch = if p.pitch != 0 { p.pitch as u64 } else { row };
    let all = pitch * i.out_height as u64;
    if p.pitch != 0 && (pitch < row || pitch % texel as u64 != 0 || all >= 1 << 31 || all > p.image_size as u64) {
        return Err(INVALID_PARAM);
    }
    if all > p.image_size as u64 {
        return Err(INVALID_SIZE);
    }
    if i.out_width.next_multiple_of(32) > max_width {
        return Err(TOO_WIDE);
    }
    Ok(pitch)
}

/// The stream's pixels in `format`, rows without a gap.
fn decode(b: &[u8], i: &ImageInfo, scale: u32, format: u16, alpha: u8) -> Result<Vec<u8>, i32> {
    let opts = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGB);
    let mut d = zune_jpeg::JpegDecoder::new_with_options(ZCursor::new(b), opts);
    let rgb = d.decode().map_err(|e| {
        crate::warn!("libSceJpegDec: a stream of {:#x} bytes does not decode: {e:?}", b.len());
        DECODE_ERROR
    })?;
    let (w, h) = (i.width as usize, i.height as usize);
    if rgb.len() != w * h * 3 {
        return Err(DECODE_ERROR);
    }
    let (ow, oh, s) = (i.out_width as usize, i.out_height as usize, scale as usize);
    let mut out = Vec::with_capacity(ow * oh * 4);
    for y in 0..oh {
        for x in 0..ow {
            // (Scaled down: the mean of the pixels one stands for.)
            let (mut sum, mut n) = ([0u32; 3], 0);
            for sy in y * s..(y * s + s).min(h) {
                for sx in x * s..(x * s + s).min(w) {
                    let p = &rgb[(sy * w + sx) * 3..][..3];
                    (sum[0], sum[1], sum[2], n) = (sum[0] + p[0] as u32, sum[1] + p[1] as u32, sum[2] + p[2] as u32, n + 1);
                }
            }
            let [r, g, b] = sum.map(|v| (v + n / 2) / n);
            match format {
                0 => out.extend([r as u8, g as u8, b as u8, alpha]),
                1 => out.extend([b as u8, g as u8, r as u8, alpha]),
                _ => out.push(((77 * r + 150 * g + 29 * b) >> 8) as u8),
            }
        }
    }
    Ok(out)
}

unsafe fn context(handle: u64) -> Option<Context> {
    if handle % 32 != 0 {
        return None;
    }
    read::<Context>(handle).filter(|c| c.this == handle)
}

sysv! {
    fn sceJpegDecQueryMemorySize(param: u64) -> i32 {
        let Some(p) = read::<CreateParam>(param) else { return INVALID_ADDR };
        work_size(&p).map_or_else(|e| e, |n| n as i32)
    }
    fn sceJpegDecCreate(param: u64, work: u64, size: u32, handle: u64) -> i32 {
        let Some(p) = read::<CreateParam>(param) else { return INVALID_ADDR };
        let need = match work_size(&p) { Ok(n) => n, Err(e) => return e };
        if work == 0 { return INVALID_ADDR; }
        if size < need { return INVALID_SIZE; }
        if !ok_out(handle, 8) || !ok_out(work, need as u64) { return INVALID_ADDR; }
        let at = work.next_multiple_of(32);
        std::ptr::write(::platform::guestspace::host(at) as *mut Context, Context { this: at, max_width: p.max_width.next_multiple_of(32) });
        std::ptr::write_unaligned(::platform::guestspace::host(handle) as *mut u64, at);
        0
    }
    fn sceJpegDecDelete(handle: u64) -> i32 {
        if context(handle).is_none() { return INVALID_HANDLE; }
        std::ptr::write(::platform::guestspace::host(handle) as *mut Context, Context { this: 0, max_width: 0 });
        0
    }
    fn sceJpegDecParseHeader(param: u64, info: u64) -> i32 {
        let Some(p) = read::<ParseParam>(param) else { return INVALID_ADDR };
        if p.jpeg == 0 { return INVALID_ADDR; }
        if p.jpeg_size == 0 { return INVALID_SIZE; }
        if !scale_ok(p.mode, p.down_scale) { return INVALID_PARAM; }
        if !ok_out(info, size_of::<ImageInfo>() as u64) || !ok(p.jpeg, p.jpeg_size as u64) { return INVALID_ADDR; }
        let b = &std::slice::from_raw_parts(::platform::guestspace::host(p.jpeg) as *const u8, p.jpeg_size as usize).to_vec()[..];
        let Some(i) = parse(b, p.down_scale) else { return INVALID_DATA };
        std::ptr::write_unaligned(::platform::guestspace::host(info) as *mut ImageInfo, i);
        0
    }
    /// Returns the image's width and height as 16 bits each. `info` may be null.
    fn sceJpegDecDecode(handle: u64, param: u64, info: u64) -> i32 {
        let Some(c) = context(handle) else { return INVALID_HANDLE };
        let Some(p) = read::<DecodeParam>(param) else { return INVALID_ADDR };
        if p.jpeg == 0 || p.image == 0 { return INVALID_ADDR; }
        if p.jpeg_size == 0 || p.image_size == 0 { return INVALID_SIZE; }
        if !scale_ok(p.mode, p.down_scale) || p.alpha > 255 { return INVALID_PARAM; }
        let Some(texel) = texel(p.format) else {
            crate::warn!("libSceJpegDec: pixel format {} is not written yet", p.format);
            return INVALID_PARAM;
        };
        if p.image % texel as u64 != 0 || !ok(p.jpeg, p.jpeg_size as u64) { return INVALID_ADDR; }
        let b = &std::slice::from_raw_parts(::platform::guestspace::host(p.jpeg) as *const u8, p.jpeg_size as usize).to_vec()[..];
        let Some(i) = parse(b, p.down_scale) else { return INVALID_DATA };
        let pitch = match fit(&i, &p, texel, c.max_width) { Ok(n) => n, Err(e) => return e };
        if !ok_out(p.image, pitch * i.out_height as u64) { return INVALID_ADDR; }
        let px = match decode(b, &i, p.down_scale as u32, p.format, p.alpha as u8) { Ok(px) => px, Err(e) => return e };
        for (y, row) in px.chunks_exact((i.out_width * texel) as usize).enumerate() {
            std::ptr::copy_nonoverlapping(row.as_ptr(), ::platform::guestspace::host(p.image + y as u64 * pitch) as *mut u8, row.len());
        }
        if ok_out(info, size_of::<ImageInfo>() as u64) {
            std::ptr::write_unaligned(::platform::guestspace::host(info) as *mut ImageInfo, i);
        }
        if i.out_width > 32767 || i.out_height > 32767 { 0 } else { (i.out_width << 16 | i.out_height) as i32 }
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceJpegDec", [
        sceJpegDecQueryMemorySize, sceJpegDecCreate, sceJpegDecDelete, sceJpegDecParseHeader, sceJpegDecDecode,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    // Two flat 8x8 blocks each: grey 40 and 200; red (200,30,30) and blue (30,30,200).
    const GREY: &[u8] = &[
        0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0xff, 0xc0, 0x00, 0x0b, 0x08, 0x00, 0x08, 0x00, 0x10,
        0x01, 0x01, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1c, 0x00, 0x00, 0x00, 0x00, 0x09, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06,
        0x07, 0x08, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xda, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00,
        0x3f, 0x00, 0x74, 0xe8, 0xa0, 0x7f, 0xff, 0xd9,
    ];
    const COLOUR: &[u8] = &[
        0xff, 0xd8, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08,
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0xff, 0xc0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x10,
        0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xff, 0xc4, 0x00, 0x1c, 0x00, 0x00,
        0x00, 0x00, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xda,
        0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3f, 0x00, 0x64, 0x0a, 0x23, 0xd5,
        0x33, 0xe7, 0xe4, 0x73, 0x8f, 0xff, 0xd9,
    ];

    fn near(a: &[u8], b: &[u8]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.abs_diff(*b) <= 6)
    }

    #[test]
    fn a_header_gives_size_colour_and_sampling() {
        let g = parse(GREY, 1).unwrap();
        assert_eq!((g.width, g.height, g.colour_space, g.components, g.attribute), (16, 8, 2, 1, 1));
        let c = parse(COLOUR, 4).unwrap();
        assert_eq!((c.width, c.height, c.colour_space, c.components), (16, 8, 1, 3));
        assert_eq!((c.ids, c.sampling, c.out_width, c.out_height), ([1, 2, 3, 0], [0x11, 0x11, 0x11, 0], 4, 2));
        assert_eq!(parse(&GREY[..20], 1), None);
        assert_eq!(parse(b"no picture", 1), None);
    }

    #[test]
    fn pixels_come_in_the_format_asked_for() {
        let c = parse(COLOUR, 1).unwrap();
        let px = decode(COLOUR, &c, 1, 0, 0x80).unwrap();
        assert_eq!(px.len(), 16 * 8 * 4);
        assert!(near(&px[..4], &[200, 30, 30, 0x80]) && near(&px[15 * 4..16 * 4], &[30, 30, 200, 0x80]), "{:?} {:?}", &px[..4], &px[60..64]);
        let px = decode(COLOUR, &c, 1, 1, 0xff).unwrap();
        assert!(near(&px[..4], &[30, 30, 200, 0xff]), "{:?}", &px[..4]);
        let g = parse(GREY, 8).unwrap();
        assert!(near(&decode(GREY, &g, 8, 11, 0).unwrap(), &[40, 200]));
    }

    /// A stream cut anywhere, or with a byte changed, is decoded or refused: no panic, and what is
    /// decoded has the size the header gave.
    #[test]
    fn a_broken_stream_is_an_error() {
        let try_it = |b: &[u8]| {
            for scale in [1, 8] {
                let Some(i) = parse(b, scale) else { continue };
                // (A changed size can be valid, up to 65535 a side: not worth decoding here.)
                if i.width as u64 * i.height as u64 > 1 << 20 {
                    continue;
                }
                if let Ok(px) = decode(b, &i, scale as u32, 0, 255) {
                    assert_eq!(px.len(), i.out_width as usize * i.out_height as usize * 4);
                }
            }
        };
        for whole in [GREY, COLOUR] {
            for n in 0..whole.len() {
                try_it(&whole[..n]);
                for v in [0, 1, 0x7f, 0x80, 0xff, whole[n] ^ 1, whole[n] ^ 0x10] {
                    let mut b = whole.to_vec();
                    b[n] = v;
                    try_it(&b);
                }
            }
        }
        let i = parse(GREY, 1).unwrap();
        assert_eq!(decode(b"no picture", &i, 1, 0, 255), Err(DECODE_ERROR));
        assert_eq!(decode(&GREY[..0x60], &i, 1, 0, 255), Err(DECODE_ERROR), "cut before its picture");
    }

    #[test]
    fn blocks_on_a_stack_are_taken() {
        let here = [0u64; 4];
        let a = here.as_ptr() as u64;
        assert!(ok(a, 32) && ok_out(a, 32));
        let (lo, size) = crate::thread::current_stack().unwrap();
        assert!(!crate::thread::on_guest_stack(lo + size - 8, 16) && !crate::thread::on_guest_stack(a, u64::MAX));
        assert!(!ok(0, 8) && !ok_out(8, 8));
    }

    #[test]
    fn an_image_must_fit_its_memory_and_decoder() {
        let c = parse(COLOUR, 1).unwrap();
        let p = DecodeParam { jpeg: 1, image: 4, coefficients: 0, jpeg_size: 1, image_size: 512, coefficients_size: 0, mode: 0, down_scale: 1, format: 0, alpha: 255, pitch: 0 };
        assert_eq!(fit(&c, &p, 4, 32), Ok(64));
        assert_eq!(fit(&c, &DecodeParam { image_size: 511, ..p }, 4, 32), Err(INVALID_SIZE));
        assert_eq!(fit(&c, &DecodeParam { pitch: 60, ..p }, 4, 32), Err(INVALID_PARAM));
        assert_eq!(fit(&c, &DecodeParam { pitch: 256, image_size: 2048, ..p }, 4, 32), Ok(256));
        assert_eq!(fit(&c, &p, 4, 0), Err(TOO_WIDE));
        assert_eq!(fit(&ImageInfo { coefficients_size: 64, ..c }, &p, 4, 32), Err(COEFFICIENT_MEMORY));
        assert_eq!(work_size(&CreateParam { size: 12, attribute: 1, max_width: 1920 }), Ok(29536 + 1936 * 54));
        assert_eq!(work_size(&CreateParam { size: 12, attribute: 3, max_width: 1920 }), Err(INVALID_PARAM));
    }
}
