//! The presenter on the real GPU: fit, scaling and format handling into offscreen targets, and
//! frames through a `CAMetalLayer` that is in no window.

use super::*;
use objc2::class;

#[test]
fn fit_keeps_the_aspect() {
    // Same aspect, and under 1% apart: the whole target.
    assert_eq!(fit(1920, 1080, 1280, 720), (0, 0, 1280, 720));
    assert_eq!(fit(1920, 1080, 1280, 726), (0, 0, 1280, 726));
    // Wider than the target: bars above and below; narrower: at the sides.
    assert_eq!(fit(1920, 1080, 1024, 768), (0, 96, 1024, 576));
    assert_eq!(fit(1440, 1080, 1920, 1080), (240, 0, 1440, 1080));
    assert_eq!(fit(3840, 2160, 2560, 1600), (0, 80, 2560, 1440));
    assert_eq!(fit(0, 0, 640, 480), (0, 0, 640, 480));
    // 1.2% apart: barred.
    let (_, y, _, h) = fit(1000, 1000, 1000, 1012);
    assert!(y > 0 && h == 1000);
}

/// A shared-storage texture (readable on the CPU).
fn texture(pf: MTLPixelFormat, w: u32, h: u32, data: Option<&[u8]>, bytes_per_texel: u32) -> Mtl<dyn MTLTexture> {
    let td = unsafe { MTLTextureDescriptor::texture2DDescriptorWithPixelFormat_width_height_mipmapped(pf, w as usize, h as usize, false) };
    td.setUsage(MTLTextureUsage::ShaderRead | MTLTextureUsage::RenderTarget);
    td.setStorageMode(MTLStorageMode::Shared);
    let t = device().dev.newTextureWithDescriptor(&td).unwrap();
    if let Some(d) = data {
        let region = MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: w as usize, height: h as usize, depth: 1 } };
        unsafe { t.replaceRegion_mipmapLevel_withBytes_bytesPerRow(region, 0, NonNull::new(d.as_ptr() as *mut c_void).unwrap(), (w * bytes_per_texel) as usize) };
    }
    resident_add(t.as_ref());
    t
}

fn read(t: &ProtocolObject<dyn MTLTexture>, bytes_per_texel: usize) -> Vec<u8> {
    let (w, h) = (t.width(), t.height());
    let mut out = vec![0u8; w * h * bytes_per_texel];
    let region = MTLRegion { origin: objc2_metal::MTLOrigin { x: 0, y: 0, z: 0 }, size: objc2_metal::MTLSize { width: w, height: h, depth: 1 } };
    unsafe { t.getBytes_bytesPerRow_fromRegion_mipmapLevel(NonNull::new(out.as_mut_ptr() as *mut c_void).unwrap(), w * bytes_per_texel, region, 0) };
    out
}

/// `src` drawn into `dst` as a frame is presented (fitted, scaled, black around it).
fn draw(src: &ProtocolObject<dyn MTLTexture>, srgb: bool, dst: &ProtocolObject<dyn MTLTexture>) {
    let d = device();
    let alloc = d.dev.newCommandAllocator().unwrap();
    let cb = d.dev.newCommandBuffer().unwrap();
    let atd = MTL4ArgumentTableDescriptor::new();
    atd.setMaxBufferBindCount(2);
    atd.setMaxTextureBindCount(1);
    atd.setMaxSamplerStateBindCount(1);
    let table = d.dev.newArgumentTableWithDescriptor_error(&atd).unwrap();
    let args = d.dev.newBufferWithLength_options(256, MTLResourceOptions::StorageModeShared).unwrap();
    resident_add(args.as_ref());
    cb.beginCommandBufferWithAllocator(&alloc);
    let rect = fit(src.width() as u32, src.height() as u32, dst.width() as u32, dst.height() as u32);
    encode(&cb, &table, (&args, 0), src, srgb, dst, rect, &[]).unwrap();
    cb.endCommandBuffer();
    flush_new_images();
    let done = d.dev.newSharedEvent().unwrap();
    let cbs = [NonNull::from(&*cb)];
    unsafe { d.queue.commit_count(NonNull::new(cbs.as_ptr() as *mut _).unwrap(), 1) };
    d.queue.signalEvent_value(done.as_ref() as &ProtocolObject<dyn MTLEvent>, 1);
    assert!(done.waitUntilSignaledValue_timeoutMS(1, 10_000), "GPU work did not finish");
}

/// A deterministic pattern: a one-texel checkerboard over a gradient (the worst case for
/// aliasing), RGBA8.
fn pattern(w: u32, h: u32) -> Vec<u8> {
    let mut v = Vec::with_capacity((w * h * 4) as usize);
    for y in 0..h {
        for x in 0..w {
            let check = if (x + y) % 2 == 0 { 255u8 } else { 0 };
            v.extend_from_slice(&[check, (x * 255 / w.max(1)) as u8, (y * 255 / h.max(1)) as u8, 255]);
        }
    }
    v
}

/// 3840x2160 into 1280x720: each pixel the mean of its 3x3 texels (a box), not a sample of them.
#[test]
fn downscale_is_a_box_not_aliased() {
    let (sw, sh, dw, dh) = (3840u32, 2160u32, 1280u32, 720u32);
    let p = pattern(sw, sh);
    let src = texture(MTLPixelFormat::RGBA8Unorm, sw, sh, Some(&p), 4);
    let dst = texture(MTLPixelFormat::RGBA8Unorm, dw, dh, None, 4);
    draw(&src, false, &dst);
    let out = read(&dst, 4);
    let mut worst = 0u8;
    for y in 0..dh {
        for x in 0..dw {
            for c in 0..3 {
                let mut sum = 0u32;
                for j in 0..3 {
                    for i in 0..3 {
                        sum += p[(((y * 3 + j) * sw + x * 3 + i) * 4 + c) as usize] as u32;
                    }
                }
                let want = (sum as f32 / 9.0).round() as u8;
                worst = worst.max(out[((y * dw + x) * 4 + c) as usize].abs_diff(want));
            }
        }
    }
    eprintln!("downscale 3:1: worst difference from a 3x3 box {worst}/255");
    assert!(worst <= 2, "{worst}");
    // (A single bilinear tap would give 0 or 255 for the checkerboard channel here.)
    let red: Vec<u8> = out.chunks(4).map(|t| t[0]).collect();
    assert!(red.iter().all(|r| (100..=160).contains(r)), "checkerboard averaged");
}

/// Same size: the bytes as they are, into a BGRA drawable format; an sRGB source too.
#[test]
fn one_to_one_keeps_the_values() {
    let (w, h) = (64u32, 48u32);
    let mut p = pattern(w, h);
    for (i, b) in p.iter_mut().enumerate() {
        *b = b.wrapping_add((i * 37) as u8);
    }
    for (srgb, pf) in [(false, MTLPixelFormat::RGBA8Unorm), (true, MTLPixelFormat::RGBA8Unorm_sRGB)] {
        let src = texture(pf, w, h, Some(&p), 4);
        let dst = texture(MTLPixelFormat::BGRA8Unorm, w, h, None, 4);
        draw(&src, srgb, &dst);
        let out = read(&dst, 4);
        let mut worst = 0u8;
        let mut exact = 0;
        for (s, d) in p.chunks(4).zip(out.chunks(4)) {
            let bgra = [s[2], s[1], s[0], s[3]];
            let diff = bgra.iter().zip(d).map(|(a, b)| a.abs_diff(*b)).max().unwrap();
            worst = worst.max(diff);
            exact += (diff == 0) as u32;
        }
        eprintln!("1:1 {}: worst {worst}, {exact}/{} texels exact", if srgb { "sRGB source" } else { "UNORM source" }, w * h);
        assert!(worst <= if srgb { 1 } else { 0 }, "{worst}");
    }
}

/// A frame narrower than the target: black bars at the sides, the frame between.
#[test]
fn letterboxed_with_black_bars() {
    let p = pattern(32, 32);
    let src = texture(MTLPixelFormat::RGBA8Unorm, 32, 32, Some(&p), 4);
    let dst = texture(MTLPixelFormat::BGRA8Unorm, 64, 32, None, 4);
    draw(&src, false, &dst);
    let out = read(&dst, 4);
    for y in 0..32usize {
        for x in 0..64usize {
            let t = &out[(y * 64 + x) * 4..][..4];
            if x < 16 || x >= 48 {
                assert_eq!(t, [0, 0, 0, 255], "bar at {x},{y}");
            } else {
                let s = &p[(y * 32 + x - 16) * 4..][..4];
                assert_eq!(t, [s[2], s[1], s[0], s[3]], "frame at {x},{y}");
            }
        }
    }
}

/// HDR: 10:10:10:2 values into the EDR layer's format unchanged.
#[test]
fn hdr_values_pass_through() {
    let (w, h) = (16u32, 8u32);
    let p: Vec<u32> = (0..w * h).map(|i| i.wrapping_mul(977_123_457).rotate_left(i % 31)).collect();
    let bytes: Vec<u8> = p.iter().flat_map(|v| v.to_le_bytes()).collect();
    let src = texture(MTLPixelFormat::RGB10A2Unorm, w, h, Some(&bytes), 4);
    let dst = texture(MTLPixelFormat::RGB10A2Unorm, w, h, None, 4);
    draw(&src, false, &dst);
    let out = read(&dst, 4);
    // (Alpha's 2 bits round to 0 or 3 the same way; compare the colour channels exactly.)
    for (a, b) in bytes.chunks(4).zip(out.chunks(4)) {
        let (a, b) = (u32::from_le_bytes(a.try_into().unwrap()), u32::from_le_bytes(b.try_into().unwrap()));
        assert_eq!(a & 0x3fff_ffff, b & 0x3fff_ffff);
    }
}

/// Frames through a `CAMetalLayer` in no window: drawables come at the layer's pixel size and
/// presenting them works (they are shown nowhere). SDR, HDR and uploaded pixels.
#[test]
fn offscreen_layer_presents() {
    autoreleasepool(|_| {
        let layer: Retained<AnyObject> = unsafe { msg_send![class!(CAMetalLayer), new] };
        unsafe {
            let _: () = msg_send![&*layer, setBounds: NSRect::new(objc2_foundation::NSPoint::new(0.0, 0.0), NSSize::new(64.0, 48.0))];
            let _: () = msg_send![&*layer, setContentsScale: 2.0f64];
        }
        let ptr = Retained::as_ptr(&layer) as *mut c_void;
        let before = STATS.each_ref().map(|s| s.load(Ordering::Relaxed));
        let p = pattern(320, 180);
        let src = texture(MTLPixelFormat::RGBA8Unorm, 320, 180, Some(&p), 4);
        for _ in 0..6 {
            show(ptr, &src, false, false, None, false);
        }
        show(ptr, &src, false, true, None, false);
        let tex = upload(&p, 320, 180).unwrap();
        show(ptr, &tex.clone(), false, false, Some(tex), false);
        let after = STATS.each_ref().map(|s| s.load(Ordering::Relaxed));
        let presented = after[PRESENTED] - before[PRESENTED];
        let dropped = after[DROPPED] - before[DROPPED];
        let size: NSSize = unsafe { msg_send![&*layer, drawableSize] };
        eprintln!("offscreen layer: {presented} presented, {dropped} dropped, drawable {}x{}", size.width, size.height);
        assert_eq!((size.width, size.height), (128.0, 96.0), "drawable at the layer's pixel size");
        assert_eq!(presented, 8);
        // The presenter drops the layer when another comes (or the process ends): done here.
        *PRESENTER.lock().unwrap() = None;
    });
}

#[test]
fn srgb_frames_show_their_stored_values() {
    assert!(reencode(Format::R8G8B8A8_SRGB) && reencode(Format::B8G8R8A8_SRGB));
    assert!(!reencode(Format::R8G8B8A8_UNORM) && !reencode(Format::A2B10G10R10_UNORM_PACK32));
}
