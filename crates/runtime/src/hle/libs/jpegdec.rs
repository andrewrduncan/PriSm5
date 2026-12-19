//! libSceJpegDec: bring-up probe. The parameter blocks' layouts are not known yet, so the first
//! calls of each entry log their pointer arguments' first 64 bytes (and any JPEG stream, FF D8 FF,
//! found through them) while answering as a decoder that accepted the work. A decoder follows
//! once the layouts are read from these logs.

use crate::hle::Registry;
use crate::{reg, sysv};
use std::sync::atomic::{AtomicU32, Ordering};

static SHOWN: AtomicU32 = AtomicU32::new(0);
const ERROR_INVALID_PARAM: i32 = 0x8065_0002u32 as i32;
const ERROR_DECODE: i32 = 0x8065_0010u32 as i32;

/// A guest pointer worth reading: guest memory the map knows, or the guest stacks (0xfb..), which
/// `mem::readable` does not answer for.
fn ok(a: u64, n: u64) -> bool {
    a >= 0x10000 && (crate::mem::readable(a, n) || (0xfb_0000_0000..0xfc_0000_0000).contains(&a))
}

fn hex(a: u64, n: u64) -> String {
    if !ok(a, n) {
        return "-".into();
    }
    let b = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
    b.chunks(8).map(|c| c.iter().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
}

/// The qwords of [a, a+64) that point at a JPEG stream.
fn jpeg_refs(a: u64) -> String {
    if !ok(a, 64) {
        return String::new();
    }
    let mut s = String::new();
    for i in 0..8 {
        let p = unsafe { std::ptr::read_unaligned((a + 8 * i) as *const u64) };
        if ok(p, 4) {
            let b = unsafe { std::slice::from_raw_parts(p as *const u8, 4) };
            if b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff {
                s += &format!(" [+{:#x} -> JPEG at {p:#x}]", 8 * i);
            }
        }
    }
    s
}

fn probe(name: &str, args: &[u64]) {
    if SHOWN.fetch_add(1, Ordering::Relaxed) >= 12 {
        return;
    }
    let mut s = format!("libSceJpegDec probe: {name}(");
    for (i, &a) in args.iter().enumerate() {
        s += &format!("{}{a:#x}", if i > 0 { ", " } else { "" });
    }
    s += ")";
    for (i, &a) in args.iter().enumerate() {
        let h = hex(a, 64);
        if h != "-" {
            s += &format!("\n    arg{i} {a:#x}: {h}{}", jpeg_refs(a));
        }
    }
    crate::info!("{s}");
}

sysv! {
    fn sceJpegDecQueryMemorySize(a0: u64, a1: u64, a2: u64, a3: u64) -> i32 {
        probe("QueryMemorySize", &[a0, a1, a2, a3]);
        0x4_0000
    }
    fn sceJpegDecCreate(a0: u64, a1: u64, a2: u64, a3: u64) -> i32 {
        probe("Create", &[a0, a1, a2, a3]);
        if ok(a3, 8) {
            *(a3 as *mut u64) = 1;
        }
        0
    }
    fn sceJpegDecDelete(a0: u64) -> i32 {
        probe("Delete", &[a0]);
        0
    }
    fn sceJpegDecParseHeader(a0: u64, a1: u64, a2: u64, a3: u64) -> i32 {
        probe("ParseHeader", &[a0, a1, a2, a3]);
        // (Guess, to see what Decode is given next: arg0 {u64 stream, u32 size, ..}; arg1 the
        // image info, width and height in its first words.)
        if ok(a0, 16) && ok(a1, 16) {
            let (data, size) = (*(a0 as *const u64), *((a0 + 8) as *const u32));
            if ok(data, size as u64) && size > 0 {
                let bytes = std::slice::from_raw_parts(data as *const u8, size as usize);
                let mut d = zune_jpeg::JpegDecoder::new(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes));
                if d.decode_headers().is_ok() {
                    if let Some(i) = d.info() {
                        crate::info!("libSceJpegDec probe: stream {data:#x}+{size:#x}: {}x{} components {}", i.width, i.height, i.components);
                        for (k, v) in [i.width as u32, i.height as u32, i.width as u32, i.height as u32].into_iter().enumerate() {
                            *((a1 + 4 * k as u64) as *mut u32) = v;
                        }
                    }
                }
            }
        }
        0
    }
    /// Decode param (layout read from GT7's calls): +0x00 u64 stream, +0x08 u64 output,
    /// +0x18 u32 stream size, +0x1c u32 output size, +0x2a u8 alpha, +0x2c u32 row pitch in
    /// bytes. Output: 8-bit RGBA rows (the alpha given).
    fn sceJpegDecDecode(handle: u64, param: u64, a2: u64, a3: u64) -> i32 {
        probe("Decode", &[handle, param, a2, a3]);
        if !ok(param, 0x30) { return ERROR_INVALID_PARAM; }
        let stream = *(param as *const u64);
        let out = *((param + 8) as *const u64);
        let size = *((param + 0x18) as *const u32) as u64;
        let out_size = *((param + 0x1c) as *const u32) as u64;
        let alpha = *((param + 0x2a) as *const u8);
        let pitch = *((param + 0x2c) as *const u32) as u64;
        if !ok(stream, size) || size == 0 || out == 0 { return ERROR_INVALID_PARAM; }
        let bytes = std::slice::from_raw_parts(stream as *const u8, size as usize);
        let opts = zune_jpeg::zune_core::options::DecoderOptions::default()
            .jpeg_set_out_colorspace(zune_jpeg::zune_core::colorspace::ColorSpace::RGBA);
        let mut d = zune_jpeg::JpegDecoder::new_with_options(zune_jpeg::zune_core::bytestream::ZCursor::new(bytes), opts);
        let px = match d.decode() {
            Ok(px) => px,
            Err(e) => {
                crate::warn!("libSceJpegDec: decode of {stream:#x}+{size:#x} failed: {e:?}");
                return ERROR_DECODE;
            }
        };
        let Some(info) = d.info() else { return ERROR_DECODE };
        let (w, h) = (info.width as u64, info.height as u64);
        let pitch = if pitch >= w * 4 { pitch } else { w * 4 };
        let rows = if out_size > 0 { h.min(out_size / pitch) } else { h };
        for y in 0..rows {
            let dst = std::slice::from_raw_parts_mut((out + y * pitch) as *mut u8, (w * 4) as usize);
            dst.copy_from_slice(&px[(y * w * 4) as usize..((y + 1) * w * 4) as usize]);
            for a in dst.chunks_exact_mut(4) { a[3] = alpha; }
        }
        static SAID: AtomicU32 = AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 4 {
            crate::info!("libSceJpegDec: decoded {stream:#x}+{size:#x}: {w}x{h} RGBA to {out:#x} pitch {pitch} ({rows} rows)");
        }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceJpegDec", [
        sceJpegDecQueryMemorySize, sceJpegDecCreate, sceJpegDecDelete, sceJpegDecParseHeader, sceJpegDecDecode,
    ]);
}
