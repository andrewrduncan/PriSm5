//! libSceJpegDec: bring-up probe. The parameter blocks' layouts are not known yet, so the first
//! calls of each entry log their pointer arguments' first 64 bytes (and any JPEG stream, FF D8 FF,
//! found through them) while answering as a decoder that accepted the work. A decoder follows
//! once the layouts are read from these logs.

use crate::hle::Registry;
use crate::{reg, sysv};
use std::sync::atomic::{AtomicU32, Ordering};

static SHOWN: AtomicU32 = AtomicU32::new(0);

fn hex(a: u64, n: u64) -> String {
    if a < 0x10000 || !crate::mem::readable(a, n) {
        return "-".into();
    }
    let b = unsafe { std::slice::from_raw_parts(a as *const u8, n as usize) };
    b.chunks(8).map(|c| c.iter().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
}

/// The qwords of [a, a+64) that point at a JPEG stream.
fn jpeg_refs(a: u64) -> String {
    if a < 0x10000 || !crate::mem::readable(a, 64) {
        return String::new();
    }
    let mut s = String::new();
    for i in 0..8 {
        let p = unsafe { std::ptr::read_unaligned((a + 8 * i) as *const u64) };
        if p >= 0x10000 && crate::mem::readable(p, 4) {
            let b = unsafe { std::slice::from_raw_parts(p as *const u8, 4) };
            if b[0] == 0xff && b[1] == 0xd8 && b[2] == 0xff {
                s += &format!(" [+{:#x} -> JPEG at {p:#x}]", 8 * i);
            }
        }
    }
    s
}

fn probe(name: &str, args: &[u64]) {
    if SHOWN.fetch_add(1, Ordering::Relaxed) >= 40 {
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
        if a3 >= 0x10000 && crate::mem::readable(a3, 8) {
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
        0
    }
    fn sceJpegDecDecode(a0: u64, a1: u64, a2: u64, a3: u64) -> i32 {
        probe("Decode", &[a0, a1, a2, a3]);
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceJpegDec", [
        sceJpegDecQueryMemorySize, sceJpegDecCreate, sceJpegDecDelete, sceJpegDecParseHeader, sceJpegDecDecode,
    ]);
}
