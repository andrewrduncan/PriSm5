//! Host H.264 decoding shared by the guest media libraries.

use openh264::decoder::{Decoder as OpenH264, DecoderConfig, Flush};
use openh264::formats::YUVSource;

pub(crate) struct Picture {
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

#[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
mod h264;
#[cfg(all(target_os = "linux", target_endian = "little"))]
mod va_sys;
#[cfg(all(target_os = "linux", target_endian = "little"))]
mod vaapi;

#[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
mod replay;

pub(crate) struct Decoder {
    backend: Backend,
    layout: Layout,
}

enum Backend {
    Software(Software),
    #[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
    Hardware {
        decoder: Box<dyn HardwareDecoder + Send>,
        replay: replay::Replay,
    },
}

struct Software {
    decoder: OpenH264,
    skip: usize,
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
struct HardwarePicture {
    picture: Picture,
    gop: u64,
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
trait HardwareDecoder {
    fn decode(&mut self, access_unit: &[u8], gop: u64) -> Result<Vec<HardwarePicture>, String>;
    fn drain(&mut self) -> Vec<HardwarePicture>;
}

impl Software {
    fn new() -> Result<Self, String> {
        // Leave pictures in the decoder until their display turn. Draining
        // each access unit can put pictures from B-frame pyramids out of order.
        let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
        let decoder = OpenH264::with_api_config(openh264::OpenH264API::from_source(), config)
            .map_err(|err| err.to_string())?;
        Ok(Self { decoder, skip: 0 })
    }

    fn decode(&mut self, access_unit: &[u8], layout: Layout) -> Result<Vec<Picture>, String> {
        let frame = self
            .decoder
            .decode(access_unit)
            .map_err(|err| err.to_string())?;
        if frame.is_some() && self.skip != 0 {
            self.skip -= 1;
            return Ok(Vec::new());
        }
        Ok(frame
            .into_iter()
            .map(|yuv| picture_from_yuv(&yuv, layout))
            .collect())
    }

    fn drain(&mut self, layout: Layout) -> Result<Vec<Picture>, String> {
        let pictures = self
            .decoder
            .flush_remaining()
            .map_err(|err| err.to_string())?;
        let skip = self.skip.min(pictures.len());
        self.skip -= skip;
        Ok(pictures
            .iter()
            .skip(skip)
            .map(|yuv| picture_from_yuv(yuv, layout))
            .collect())
    }
}

impl Decoder {
    pub(crate) fn new(layout: Layout) -> Result<Self, String> {
        Self::configured(layout, std::env::var("DS_VIDEO_DECODE").ok().as_deref())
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
        #[cfg(not(all(target_os = "linux", target_endian = "little")))]
        Self::with_software(layout)
    }

    #[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
    fn select(
        layout: Layout,
        hardware: Result<Box<dyn HardwareDecoder + Send>, String>,
    ) -> Result<Self, String> {
        match hardware {
            Ok(decoder) => Ok(Self::with_hardware(layout, decoder)),
            Err(err) => {
                static WARNED: std::sync::Once = std::sync::Once::new();
                WARNED.call_once(|| {
                    crate::info!("video decode: VA-API unavailable, using OpenH264 ({err})")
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

    #[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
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
        match &mut self.backend {
            Backend::Software(software) => software.decode(access_unit, self.layout),
            #[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
            Backend::Hardware { decoder, replay } => {
                let recorded = replay.record(access_unit);
                let recorded_unit = recorded.is_ok();
                let result = recorded.and_then(|gop| decoder.decode(access_unit, gop));
                match result {
                    Ok(pictures) => Ok(replay.output(pictures)),
                    Err(err) => {
                        crate::warn!(
                            "video decode: VA-API failed, replaying with OpenH264 ({err})"
                        );
                        let mut software = Software::new()?;
                        let mut pictures = replay.restart(&mut software, self.layout);
                        if !recorded_unit {
                            let current = software.decode(access_unit, self.layout);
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
            #[cfg(any(all(target_os = "linux", target_endian = "little"), test))]
            Backend::Hardware { decoder, replay } => Ok(replay.output(decoder.drain())),
        }
    }
}

fn picture_from_yuv(yuv: &impl YUVSource, layout: Layout) -> Picture {
    let (width, height) = yuv.dimensions();
    let (width, height) = (width as u32, height as u32);
    let (copy_width, pitch, rows) = layout.dimensions(width, height);
    Picture {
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
