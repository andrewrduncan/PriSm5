//! `filmimg <image>[,<image>|=<program>...]` / `filmimg off` (control command, diagnosis): beside a
//! film of the shown pictures (`bench frames`), small copies of images inside the frame, a few per
//! flip and without waiting for the GPU: which pass a fault of single frames appears in.
//!
//! An image is named by its guest address (hex) and copied right behind a dispatch that reads it, as
//! that dispatch read it, once per reading program and flip (`READERS` at most). `=<hex>` names a
//! program by its code (`emucheck`'s hash): every 2D image it reads, at its first dispatch of a flip.
//! Every n-th row is copied on the GPU, every n-th texel of it kept, to `<run>/film/`
//! `<flip>_<program>_<which copy>_<image>_<w>x<h>x<texel bytes>_<format>.raw`. Reads by draws are not seen.

use super::desc::Tsharp;
use super::hal;
use super::shaders::{Prepared, Resolved};
use parking_lot::Mutex;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Programs per image and flip; images per program; copies of one image for one program and flip
/// (two: a parallel chunk dropped at its turn takes its copy along, its dispatch is recorded again).
const READERS: usize = 3;
const IMAGES: usize = 12;
const TAKES: u32 = 2;
/// The most columns kept.
const WIDTH: u32 = 480;

static ON: AtomicBool = AtomicBool::new(false);

/// `filmbuf <buffer>[,...]` / `filmbuf off`: behind every dispatch that binds one of these guest
/// addresses, the first `BYTES` of each of them that it binds, to `<run>/film/`
/// `b<flip>_<count>_<program>_<resource>_<buffer>_s<stride>.bin` (the count: such copies this flip, in
/// recording order).
static BUFS_ON: AtomicBool = AtomicBool::new(false);
static BUFS: Mutex<Vec<u64>> = Mutex::new(Vec::new());
static NTH: Mutex<(u64, u32)> = Mutex::new((0, 0));
const BYTES: u64 = 1 << 20;

#[inline]
pub fn buffers_on() -> bool {
    BUFS_ON.load(Ordering::Relaxed)
}

pub fn set_buffers(list: &str) -> Result<(), String> {
    let v: Option<Vec<u64>> = if list == "off" { Some(Vec::new()) } else { list.split(',').map(|a| u64::from_str_radix(a.trim().trim_start_matches("0x"), 16).ok()).collect() };
    let v = v.ok_or("usage: filmbuf <hex buffer>[,...] | off")?;
    let c = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
    crate::info!("filmbuf: buffers {v:x?}; copies recorded so far {}, written {}, refused {}", c[0], c[1], c[2]);
    BUFS_ON.store(!v.is_empty(), Ordering::Relaxed);
    *BUFS.lock() = v;
    Ok(())
}

/// The buffers to copy behind this dispatch: (resource, bytes, their file).
pub fn wanted_buffers(addr: u64, p: &Prepared) -> Vec<(usize, u64, Film)> {
    let list = BUFS.lock().clone();
    let mut out = Vec::new();
    let flip = super::verify::check_flip();
    let mut nth = 0;
    for (i, r) in p.resources.iter().enumerate() {
        let Resolved::Buffer(v) = r else { continue };
        let Some(n) = v.byte_size().filter(|&n| n >= 4 && list.contains(&v.base)) else { continue };
        if out.is_empty() {
            let mut g = NTH.lock();
            *g = if g.0 == flip { (flip, g.1 + 1) } else { (flip, 1) };
            nth = g.1;
        }
        let n = n.min(BYTES) & !3;
        let name = format!("b{flip}_{nth:03}_{addr:010x}_{i:02}_{:010x}_s{}{}", v.base, v.stride, if p.tr.plan.resources[i].written { "w" } else { "" });
        out.push((i, n, Film { name, width: n as u32, rows: 1, texel: 1, step: 1 }));
    }
    COUNTS[0].fetch_add(out.len() as u64, Ordering::Relaxed);
    out
}

pub fn refused() {
    COUNTS[2].fetch_add(1, Ordering::Relaxed);
}
static LIST: Mutex<(Vec<u64>, Vec<u64>)> = Mutex::new((Vec::new(), Vec::new()));
/// This flip's copies by (program, image, format), and the readers seen of each image.
static TAKEN: Mutex<(u64, Option<HashMap<(u64, u64, u16), u32>>)> = Mutex::new((0, None));
/// [copies recorded, written, refused (format, size, not cached, no memory)].
static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

pub fn set(list: &str) -> Result<(), String> {
    if list == "off" {
        ON.store(false, Ordering::Relaxed);
        let c = COUNTS.each_ref().map(|c| c.load(Ordering::Relaxed));
        crate::info!("filmimg: off; copies recorded {}, written {}, refused {}", c[0], c[1], c[2]);
        return Ok(());
    }
    let hex = |a: &str| u64::from_str_radix(a.trim_start_matches("0x"), 16).ok();
    let (mut images, mut codes) = (Vec::new(), Vec::new());
    for a in list.split(',').map(str::trim) {
        let (to, v) = match a.strip_prefix('=') {
            Some(c) => (&mut codes, hex(c)),
            None => (&mut images, hex(a)),
        };
        to.push(v.ok_or("usage: filmimg <hex image>|=<hex program hash>[,...] | off")?);
    }
    crate::info!("filmimg: images {images:x?}, programs {codes:x?}");
    *LIST.lock() = (images, codes);
    ON.store(true, Ordering::Relaxed);
    Ok(())
}

/// One copy to make: the image, its size, what a kept texel and row are.
pub struct Take {
    pub image: hal::Image,
    pub regions: Vec<hal::BufferImageCopy>,
    pub bytes: u64,
    pub film: Film,
}

/// What the copy's file is named and how its rows are thinned out.
pub struct Film {
    name: String,
    width: u32,
    rows: u32,
    texel: u32,
    step: u32,
}

/// The copies to make behind a dispatch of the program at `addr`.
pub fn wanted(addr: u64, p: &Prepared) -> Vec<Take> {
    let (images, codes) = LIST.lock().clone();
    let whole = super::emucheck::starts_with_code(addr, &codes);
    let flip = super::verify::check_flip();
    let mut out = Vec::new();
    for (i, r) in p.resources.iter().enumerate() {
        let Resolved::Image(t) = r else { continue };
        if p.tr.plan.resources[i].written || t.ty != 9 || !(whole || images.contains(&t.base)) || out.len() >= IMAGES {
            continue;
        }
        let nth = {
            let mut g = TAKEN.lock();
            if g.0 != flip || g.1.is_none() {
                *g = (flip, Some(HashMap::new()));
            }
            let m = g.1.as_mut().unwrap();
            let k = (addr, t.base, t.format);
            if !whole && !m.contains_key(&k) && m.keys().filter(|x| x.1 == t.base).count() >= READERS {
                continue;
            }
            let n = m.entry(k).or_insert(0);
            if *n >= TAKES {
                continue;
            }
            *n += 1;
            *n
        };
        match take(flip, nth, addr, t) {
            Some(x) => out.push(x),
            None => {
                COUNTS[2].fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    COUNTS[0].fetch_add(out.len() as u64, Ordering::Relaxed);
    out
}

fn take(flip: u64, nth: u32, addr: u64, t: &Tsharp) -> Option<Take> {
    let (image, key) = super::images::with(|im| im.cached_of(t))?;
    let depth = super::images::is_depth(key.format);
    let texel = if depth { 4 } else { super::images::texel_bytes(key.format) };
    // (The view's first level.)
    let level = t.base_level.min(key.levels - 1);
    let (w, h) = ((key.width >> level).max(1), (key.height >> level).max(1));
    // (Depth formats of other sizes copy as 4 bytes only where the aspect is D32.)
    if texel == 0 || w as u64 * h as u64 > 1 << 25 || depth && key.format != hal::Format::D32_SFLOAT && key.format != hal::Format::D32_SFLOAT_S8_UINT {
        return None;
    }
    let step = w.div_ceil(WIDTH).max(1);
    let rows = h.div_ceil(step);
    let line = (w * texel) as u64;
    let aspect = if depth { hal::Aspects::DEPTH } else { hal::Aspects::COLOR };
    let regions = (0..rows)
        .map(|k| {
            let mut r = hal::BufferImageCopy::default()
                .buffer_offset(k as u64 * line)
                .image_subresource(hal::ImageLayers { aspect_mask: aspect, mip_level: level, base_array_layer: 0, layer_count: 1 })
                .image_extent(hal::Extent3D { width: w, height: 1, depth: 1 });
            r.image_offset.y = (k * step) as i32;
            r
        })
        .collect();
    let kept = w.div_ceil(step);
    let name = format!("{flip}_{addr:010x}_{nth}_{:010x}_{kept}x{rows}x{texel}_{:?}", t.base, key.format);
    Some(Take { image, regions, bytes: line * rows as u64, film: Film { name, width: w, rows, texel, step } })
}

/// The copy arrived at `src`: thinned out and written on a thread of its own.
pub fn written(f: &Film, src: *const u8, len: u64) {
    let Some(dir) = crate::run_dir().map(|d| d.join("film")) else { return };
    if f.step == 1 && f.texel == 1 {
        let out = unsafe { std::slice::from_raw_parts(src, len as usize) }.to_vec();
        let path = dir.join(format!("{}.bin", f.name));
        std::thread::spawn(move || {
            let _ = std::fs::create_dir_all(&dir);
            if std::fs::write(path, out).is_ok() {
                COUNTS[1].fetch_add(1, Ordering::Relaxed);
            }
        });
        return;
    }
    let (texel, line) = (f.texel as usize, (f.width * f.texel) as usize);
    let mut out = Vec::with_capacity(f.rows as usize * (f.width.div_ceil(f.step)) as usize * texel);
    for y in 0..f.rows as usize {
        for x in (0..f.width as usize).step_by(f.step as usize) {
            out.extend_from_slice(unsafe { std::slice::from_raw_parts(src.add(y * line + x * texel), texel) });
        }
    }
    let path = dir.join(format!("{}.raw", f.name));
    std::thread::spawn(move || {
        let _ = std::fs::create_dir_all(&dir);
        if std::fs::write(path, out).is_ok() {
            COUNTS[1].fetch_add(1, Ordering::Relaxed);
        }
    });
}
