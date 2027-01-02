//! Host H.264 decoding shared by the guest media libraries.

use openh264::decoder::{Decoder as OpenH264, DecoderConfig, Flush};
use openh264::formats::YUVSource;

pub(crate) struct Picture {
    pub tag: u64,
    pub width: u32,
    pub height: u32,
    pub nv12: Vec<u8>,
}

#[derive(Clone, Copy)]
pub(crate) enum Layout {
    VideoDec2,
    AvPlayer { width: u32, pitch: u32, rows: u32 },
}

impl Layout {
    fn dimensions(self, width: u32, height: u32) -> (u32, u32, u32) {
        match self {
            Self::VideoDec2 => (
                width,
                width.next_multiple_of(256),
                height.next_multiple_of(16),
            ),
            Self::AvPlayer { width, pitch, rows } => (width, pitch, rows),
        }
    }
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
// (VideoToolbox reads the macroblock data's parameters itself.)
#[cfg_attr(target_os = "macos", allow(dead_code))]
mod h264;
#[cfg(all(target_os = "linux", target_endian = "little"))]
mod va_sys;
#[cfg(all(target_os = "linux", target_endian = "little"))]
mod vaapi;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod videotoolbox;

/// The host's hardware decoder, for the log.
#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
const HARDWARE: &str = if cfg!(target_os = "macos") { "VideoToolbox" } else { "VA-API" };

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
mod replay;

pub(crate) struct Decoder {
    backend: Backend,
    layout: Layout,
}

enum Backend {
    Software(Software),
    #[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
    Hardware {
        decoder: Box<dyn HardwareDecoder + Send>,
        replay: replay::Replay,
    },
}

struct Software {
    decoder: OpenH264,
    skip: usize,
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
struct HardwarePicture {
    picture: Picture,
    gop: u64,
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
trait HardwareDecoder {
    fn decode(&mut self, access_unit: &[u8], gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String>;
    fn drain(&mut self) -> Vec<HardwarePicture>;
}

impl Software {
    fn new() -> Result<Self, String> {
        let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
        let decoder = OpenH264::with_api_config(openh264::OpenH264API::from_source(), config)
            .map_err(|err| err.to_string())?;
        Ok(Self { decoder, skip: 0 })
    }

    fn decode(&mut self, access_unit: &[u8], layout: Layout, tag: u64) -> Result<Vec<Picture>, String> {
        let len = i32::try_from(access_unit.len()).map_err(|_| "H.264 access unit too large")?;
        let mut dst = [std::ptr::null_mut::<u8>(); 3];
        let mut info = openh264_sys2::SBufferInfo { uiInBsTimeStamp: tag, ..Default::default() };
        // SAFETY: input and both outputs live through the call. The decoder is exclusively owned.
        let state = unsafe { self.decoder.raw_api().decode_frame_no_delay(access_unit.as_ptr(), len, dst.as_mut_ptr(), &mut info) };
        if state != 0 { return Err(format!("H.264 decoding state {state:#x}")); }
        Ok(self.take(&dst, &info, layout)?.into_iter().collect())
    }

    fn drain(&mut self, layout: Layout) -> Result<Vec<Picture>, String> {
        let mut left: i32 = 0;
        // SAFETY: this decoder option writes an i32.
        let state = unsafe { self.decoder.raw_api().get_option(openh264_sys2::DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER, (&raw mut left).cast()) };
        if state != 0 || !(0..=64).contains(&left) { return Err(format!("H.264 remaining frames: {state:#x}, {left}")); }
        let mut pictures = Vec::new();
        for _ in 0..left {
            let mut dst = [std::ptr::null_mut::<u8>(); 3];
            let mut info = openh264_sys2::SBufferInfo::default();
            // SAFETY: both outputs live through the call.
            let state = unsafe { self.decoder.raw_api().flush_frame(dst.as_mut_ptr(), &mut info) };
            if state != 0 { return Err(format!("H.264 flushing state {state:#x}")); }
            pictures.extend(self.take(&dst, &info, layout)?);
        }
        Ok(pictures)
    }

    fn take(&mut self, dst: &[*mut u8; 3], info: &openh264_sys2::SBufferInfo, layout: Layout) -> Result<Option<Picture>, String> {
        if info.iBufferStatus == 0 { return Ok(None); }
        if dst.iter().any(|p| p.is_null()) { return Err("H.264 returned no picture planes".into()); }
        if self.skip != 0 { self.skip -= 1; return Ok(None); }
        // SAFETY: iBufferStatus reports a picture, making sSystemBuffer the live union member.
        let b = unsafe { info.UsrData.sSystemBuffer };
        let positive = |x: i32| usize::try_from(x).ok().filter(|&n| n != 0).ok_or("invalid H.264 plane size");
        let (w, h, ys, cs) = (positive(b.iWidth)?, positive(b.iHeight)?, positive(b.iStride[0])?, positive(b.iStride[1])?);
        if ys < w || cs < w.div_ceil(2) { return Err("H.264 plane stride is too short".into()); }
        let ylen = h.checked_mul(ys).ok_or("H.264 luma size overflow")?;
        let clen = h.div_ceil(2).checked_mul(cs).ok_or("H.264 chroma size overflow")?;
        // SAFETY: OpenH264 owns these planes through the next decode/flush; copy them now.
        let planes = unsafe { Planes { size: (w, h), strides: (ys, cs), planes: [
            std::slice::from_raw_parts(dst[0], ylen),
            std::slice::from_raw_parts(dst[1], clen),
            std::slice::from_raw_parts(dst[2], clen),
        ] } };
        Ok(Some(picture_from_yuv(&planes, layout, info.uiOutYuvTimeStamp)))
    }
}

struct Planes<'a> {
    size: (usize, usize),
    strides: (usize, usize),
    planes: [&'a [u8]; 3],
}

impl YUVSource for Planes<'_> {
    fn dimensions(&self) -> (usize, usize) { self.size }
    fn strides(&self) -> (usize, usize, usize) { (self.strides.0, self.strides.1, self.strides.1) }
    fn y(&self) -> &[u8] { self.planes[0] }
    fn u(&self) -> &[u8] { self.planes[1] }
    fn v(&self) -> &[u8] { self.planes[2] }
}

impl Decoder {
    pub(crate) fn new(layout: Layout) -> Result<Self, String> {
        Self::configured(layout, std::env::var("DS_VIDEO_DECODE").ok().as_deref())
    }

    #[cfg(test)]
    pub(crate) fn software_for_test(layout: Layout) -> Result<Self, String> {
        Self::with_software(layout)
    }

    fn configured(layout: Layout, mode: Option<&str>) -> Result<Self, String> {
        // Driver workaround. Bypass even library loading and device discovery.
        if mode == Some("software") {
            return Self::with_software(layout);
        }
        #[cfg(all(target_os = "linux", target_endian = "little"))]
        {
            let hardware = vaapi::Decoder::new(layout)
                .map(|decoder| Box::new(decoder) as Box<dyn HardwareDecoder + Send>);
            Self::select(layout, hardware)
        }
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let hardware = videotoolbox::Decoder::new(layout)
                .map(|decoder| Box::new(decoder) as Box<dyn HardwareDecoder + Send>);
            Self::select(layout, hardware)
        }
        #[cfg(not(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"))))]
        Self::with_software(layout)
    }

    #[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
    fn select(
        layout: Layout,
        hardware: Result<Box<dyn HardwareDecoder + Send>, String>,
    ) -> Result<Self, String> {
        match hardware {
            Ok(decoder) => Ok(Self::with_hardware(layout, decoder)),
            Err(err) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    crate::info!("video decode: {HARDWARE} unavailable, using OpenH264 ({err})")
                });
                Self::with_software(layout)
            }
        }
    }

    fn with_software(layout: Layout) -> Result<Self, String> {
        Ok(Self {
            backend: Backend::Software(Software::new()?),
            layout,
        })
    }

    #[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
    fn with_hardware(layout: Layout, decoder: Box<dyn HardwareDecoder + Send>) -> Self {
        Self {
            backend: Backend::Hardware {
                decoder,
                replay: replay::Replay::default(),
            },
            layout,
        }
    }

    pub(crate) fn decode(&mut self, access_unit: &[u8]) -> Result<Vec<Picture>, String> {
        self.decode_tagged(access_unit, 0)
    }

    pub(crate) fn decode_tagged(&mut self, access_unit: &[u8], tag: u64) -> Result<Vec<Picture>, String> {
        match &mut self.backend {
            Backend::Software(software) => software.decode(access_unit, self.layout, tag),
            #[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
            Backend::Hardware { decoder, replay } => {
                let recorded = replay.record_tagged(access_unit, tag);
                let recorded_unit = recorded.is_ok();
                let result = recorded.and_then(|gop| decoder.decode(access_unit, gop, tag));
                match result {
                    Ok(pictures) => Ok(replay.output(pictures)),
                    Err(err) => {
                        crate::warn!(
                            "video decode: {HARDWARE} failed, replaying with OpenH264 ({err})"
                        );
                        let mut software = Software::new()?;
                        let mut pictures = replay.restart(&mut software, self.layout);
                        if !recorded_unit {
                            let current = software.decode(access_unit, self.layout, tag);
                            pictures = pictures.and_then(|mut frames| {
                                frames.extend(current?);
                                Ok(frames)
                            });
                        }
                        self.backend = Backend::Software(software);
                        pictures
                    }
                }
            }
        }
    }

    pub(crate) fn drain(&mut self) -> Result<Vec<Picture>, String> {
        match &mut self.backend {
            Backend::Software(software) => software.drain(self.layout),
            #[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64"), test))]
            Backend::Hardware { decoder, replay } => Ok(replay.output(decoder.drain())),
        }
    }
}

fn picture_from_yuv(yuv: &impl YUVSource, layout: Layout, tag: u64) -> Picture {
    let (width, height) = yuv.dimensions();
    let (width, height) = (width as u32, height as u32);
    let (copy_width, pitch, rows) = layout.dimensions(width, height);
    Picture {
        tag,
        width,
        height,
        nv12: nv12(yuv, copy_width, pitch, rows),
    }
}

/// I420 planes into an NV12 frame of `pitch` x `height` luma rows (black past the picture),
/// in bands on a few threads (a 4K frame is 12 MiB: on one thread a good part of a 60 fps
/// frame's time).
fn nv12(yuv: &impl openh264::formats::YUVSource, width: u32, pitch: u32, height: u32) -> Vec<u8> {
    let (pitch, height) = (pitch as usize, height as usize);
    let mut out = vec![16u8; pitch * height];
    out.resize(pitch * height * 3 / 2, 128);
    let (w, h) = yuv.dimensions();
    let (w, h) = (w.min(width as usize).min(pitch), h.min(height));
    let (sy, su, sv) = yuv.strides();
    let (y, u, v) = (yuv.y(), yuv.u(), yuv.v());
    let (luma, chroma) = out.split_at_mut(pitch * height);
    // Bands of luma rows (an even count, so each band's chroma rows are its own).
    let bands = if w * h >= 1 << 20 { 4 } else { 1 };
    let rows = h.div_ceil(bands).next_multiple_of(2).max(2);
    std::thread::scope(|scope| {
        for (b, (lb, cb)) in luma
            .chunks_mut(rows * pitch)
            .zip(chroma.chunks_mut(rows / 2 * pitch))
            .enumerate()
        {
            let r0 = b * rows;
            if r0 >= h {
                break;
            }
            let mut work = move || {
                for r in r0..(r0 + rows).min(h) {
                    let o = (r - r0) * pitch;
                    lb[o..o + w].copy_from_slice(&y[r * sy..r * sy + w]);
                }
                for r in r0 / 2..((r0 + rows).min(h)).div_ceil(2) {
                    let o = (r - r0 / 2) * pitch;
                    let row = &mut cb[o..o + w.div_ceil(2) * 2];
                    let (ur, vr) = (&u[r * su..], &v[r * sv..]);
                    for (c, px) in row.chunks_exact_mut(2).enumerate() {
                        px[0] = ur[c];
                        px[1] = vr[c];
                    }
                }
            };
            if bands == 1 {
                work();
            } else {
                scope.spawn(work);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests;

#[cfg(test)]
pub(crate) fn fixture_units() -> Vec<Vec<u8>> {
    tests::units()
}
