//! macOS H.264 decoder: the chip's video decoder through VideoToolbox. Each access unit is decoded
//! before `decode` returns, in decoding order; `Dpb` gives the pictures their display order, as for
//! VA-API. What it refuses (interlaced video, lost pictures) goes to the software decoder.

use super::h264::{self, Dpb, PocState, Pps, SliceHeader, Sps};
use super::{HardwareDecoder, HardwarePicture, Layout, Picture};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_int, c_void};
use std::ptr::{null, null_mut};

type Ref = *const c_void;
type OsStatus = i32;

#[repr(C)]
#[derive(Clone, Copy)]
struct CmTime {
    value: i64,
    timescale: i32,
    flags: u32,
    epoch: i64,
}

#[repr(C)]
struct OutputCallback {
    call: extern "C" fn(*mut c_void, *mut c_void, OsStatus, u32, Ref, CmTime, CmTime),
    context: *mut c_void,
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    static kCFTypeArrayCallBacks: c_void;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
    static kCFAllocatorNull: Ref;
    fn CFRelease(r: Ref);
    fn CFRetain(r: Ref) -> Ref;
    fn CFNumberCreate(allocator: Ref, kind: isize, value: *const c_void) -> Ref;
    fn CFArrayCreate(allocator: Ref, values: *const Ref, n: isize, callbacks: *const c_void) -> Ref;
    fn CFDictionaryCreate(allocator: Ref, keys: *const Ref, values: *const Ref, n: isize, k: *const c_void, v: *const c_void) -> Ref;
}

#[link(name = "CoreMedia", kind = "framework")]
unsafe extern "C" {
    fn CMVideoFormatDescriptionCreateFromH264ParameterSets(allocator: Ref, n: usize, sets: *const *const u8, sizes: *const usize, nal_len: c_int, out: *mut Ref) -> OsStatus;
    fn CMBlockBufferCreateWithMemoryBlock(allocator: Ref, block: *mut c_void, len: usize, block_allocator: Ref, source: *const c_void, offset: usize, data_len: usize, flags: u32, out: *mut Ref) -> OsStatus;
    fn CMSampleBufferCreateReady(allocator: Ref, data: Ref, format: Ref, samples: isize, timings: isize, timing: *const c_void, sizes: isize, size: *const usize, out: *mut Ref) -> OsStatus;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    static kCVPixelBufferPixelFormatTypeKey: Ref;
    fn CVPixelBufferLockBaseAddress(b: Ref, flags: u64) -> i32;
    fn CVPixelBufferUnlockBaseAddress(b: Ref, flags: u64) -> i32;
    fn CVPixelBufferGetPixelFormatType(b: Ref) -> u32;
    fn CVPixelBufferGetWidth(b: Ref) -> usize;
    fn CVPixelBufferGetHeight(b: Ref) -> usize;
    fn CVPixelBufferGetBaseAddressOfPlane(b: Ref, plane: usize) -> *const u8;
    fn CVPixelBufferGetBytesPerRowOfPlane(b: Ref, plane: usize) -> usize;
}

#[link(name = "VideoToolbox", kind = "framework")]
unsafe extern "C" {
    fn VTDecompressionSessionCreate(allocator: Ref, format: Ref, spec: Ref, attributes: Ref, callback: *const OutputCallback, out: *mut Ref) -> OsStatus;
    fn VTDecompressionSessionCanAcceptFormatDescription(session: Ref, format: Ref) -> u8;
    fn VTDecompressionSessionDecodeFrame(session: Ref, sample: Ref, flags: u32, frame: *mut c_void, info: *mut u32) -> OsStatus;
    fn VTDecompressionSessionInvalidate(session: Ref);
}

/// NV12, video range and full range: whichever the stream is, its values unchanged.
const NV12: [u32; 2] = [u32::from_be_bytes(*b"420v"), u32::from_be_bytes(*b"420f")];
const READ_ONLY: u64 = 1;

/// An owned Core Foundation object.
struct Owned(Ref);

// SAFETY: these objects may be used from any thread; the decoder that owns them is used by one at
// a time.
unsafe impl Send for Owned {}

impl Drop for Owned {
    fn drop(&mut self) {
        // SAFETY: created or retained by this owner.
        unsafe { CFRelease(self.0) }
    }
}

fn made(what: &str, status: OsStatus, r: Ref) -> Result<Owned, String> {
    if status != 0 || r.is_null() {
        return Err(format!("{what}: {status}"));
    }
    Ok(Owned(r))
}

struct Session(Owned);

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the session is alive until its owner's release, after this.
        unsafe { VTDecompressionSessionInvalidate(self.0.0) }
    }
}

/// What the callback leaves for the frame being decoded.
struct Decoded {
    status: OsStatus,
    image: Option<Owned>,
}

extern "C" fn decoded(_: *mut c_void, frame: *mut c_void, status: OsStatus, _: u32, image: Ref, _: CmTime, _: CmTime) {
    // SAFETY: `frame` is `Session::decode`'s `Decoded`, which waits for this call.
    let out = unsafe { &mut *frame.cast::<Decoded>() };
    out.status = status;
    if !image.is_null() {
        // SAFETY: a live image, retained past this call.
        out.image = Some(Owned(unsafe { CFRetain(image) }));
    }
}

impl Session {
    fn new(format: &Owned) -> Result<Self, String> {
        // SAFETY: every object passed is alive through the calls, which copy or retain it.
        unsafe {
            let kinds = NV12.map(|k| Owned(CFNumberCreate(null(), 3, (&raw const k).cast())));
            let kinds = Owned(CFArrayCreate(null(), [kinds[0].0, kinds[1].0].as_ptr(), 2, &raw const kCFTypeArrayCallBacks));
            let attributes = Owned(CFDictionaryCreate(null(), [kCVPixelBufferPixelFormatTypeKey].as_ptr(), [kinds.0].as_ptr(), 1, &raw const kCFTypeDictionaryKeyCallBacks, &raw const kCFTypeDictionaryValueCallBacks));
            let callback = OutputCallback { call: decoded, context: null_mut() };
            let mut out = null();
            let status = VTDecompressionSessionCreate(null(), format.0, null(), attributes.0, &callback, &mut out);
            made("VTDecompressionSessionCreate", status, out).map(Session)
        }
    }

    fn accepts(&self, format: &Owned) -> bool {
        // SAFETY: both are alive.
        unsafe { VTDecompressionSessionCanAcceptFormatDescription(self.0.0, format.0) != 0 }
    }

    /// Decodes one picture's NAL units (each after its 4-byte size).
    fn decode(&self, format: &Owned, avcc: &mut [u8]) -> Result<Owned, String> {
        let mut out = Decoded { status: 0, image: None };
        // SAFETY: `avcc` and `out` outlive the synchronous decode (no asynchronous flag: the
        // callback has returned when it does); the block buffer does not free `avcc`.
        let status = unsafe {
            let (mut block, mut sample) = (null(), null());
            let s = CMBlockBufferCreateWithMemoryBlock(null(), avcc.as_mut_ptr().cast(), avcc.len(), kCFAllocatorNull, null(), 0, avcc.len(), 0, &mut block);
            let block = made("CMBlockBufferCreateWithMemoryBlock", s, block)?;
            let size = avcc.len();
            let s = CMSampleBufferCreateReady(null(), block.0, format.0, 1, 0, null(), 1, &size, &mut sample);
            let sample = made("CMSampleBufferCreateReady", s, sample)?;
            VTDecompressionSessionDecodeFrame(self.0.0, sample.0, 0, (&raw mut out).cast(), null_mut())
        };
        match out.image {
            Some(image) if status == 0 && out.status == 0 => Ok(image),
            _ => Err(format!("VTDecompressionSessionDecodeFrame: {status}, picture {}", out.status)),
        }
    }
}

/// `image` as the guest's NV12 frame. The image is the visible picture or the whole coded one.
fn copy_image(image: &Owned, sps: &Sps, layout: Layout, tag: u64) -> Result<Picture, String> {
    let (left, top, width, height) = sps.visible();
    let coded = sps.coded_size();
    // SAFETY: a live pixel buffer, locked while its planes are read.
    unsafe {
        let kind = CVPixelBufferGetPixelFormatType(image.0);
        if !NV12.contains(&kind) {
            return Err(format!("VideoToolbox gave pixel format {kind:#x}"));
        }
        let size = (CVPixelBufferGetWidth(image.0) as u32, CVPixelBufferGetHeight(image.0) as u32);
        let (left, top) = if size == (width, height) {
            (0, 0)
        } else if size == coded {
            (left as usize, top as usize)
        } else {
            return Err(format!("VideoToolbox gave a {}x{} picture for {width}x{height}", size.0, size.1));
        };
        let (copy_width, pitch, rows) = layout.dimensions(width, height);
        let (pitch, rows) = (pitch as usize, rows as usize);
        let w = (width.min(copy_width) as usize).min(pitch);
        let h = (height as usize).min(rows);
        let uv_w = w.next_multiple_of(2);
        if left % 2 != 0 || top % 2 != 0 || uv_w > pitch {
            return Err("unsupported H.264 picture crop".into());
        }
        let mut nv12 = vec![16u8; pitch * rows];
        nv12.resize(pitch * rows * 3 / 2, 128);
        let (y, uv) = nv12.split_at_mut(pitch * rows);
        let locked = CVPixelBufferLockBaseAddress(image.0, READ_ONLY);
        if locked != 0 {
            return Err(format!("CVPixelBufferLockBaseAddress: {locked}"));
        }
        let mut fits = true;
        for (plane, dst, top, copy_rows, bytes) in [(0, y, top, h, w), (1, uv, top / 2, h.div_ceil(2), uv_w)] {
            let (base, stride) = (CVPixelBufferGetBaseAddressOfPlane(image.0, plane), CVPixelBufferGetBytesPerRowOfPlane(image.0, plane));
            if base.is_null() || stride < left + bytes {
                fits = false;
                break;
            }
            for (r, row) in dst.chunks_exact_mut(pitch).take(copy_rows).enumerate() {
                row[..bytes].copy_from_slice(std::slice::from_raw_parts(base.add((top + r) * stride + left), bytes));
            }
        }
        CVPixelBufferUnlockBaseAddress(image.0, READ_ONLY);
        if !fits {
            return Err("VideoToolbox gave a picture without its planes".into());
        }
        Ok(Picture { tag, width, height, nv12 })
    }
}

pub(super) struct Decoder {
    layout: Layout,
    sps: HashMap<u8, Sps>,
    pps: HashMap<u8, Pps>,
    /// The parameter sets as sent, by NAL type and id; `format` describes them all.
    sets: BTreeMap<(u8, u8), Vec<u8>>,
    format: Option<Owned>,
    session: Option<Session>,
    poc: PocState,
    dpb: Dpb<HardwarePicture>,
}

impl Decoder {
    pub fn new(layout: Layout) -> Result<Self, String> {
        Ok(Self {
            layout,
            sps: HashMap::new(),
            pps: HashMap::new(),
            sets: BTreeMap::new(),
            format: None,
            session: None,
            poc: PocState::default(),
            dpb: Dpb::default(),
        })
    }

    fn keep_set(&mut self, kind: u8, id: u8, nal: &[u8]) {
        if self.sets.get(&(kind, id)).is_none_or(|old| old != nal) {
            self.sets.insert((kind, id), nal.to_vec());
            self.format = None;
        }
    }

    fn describe(&self) -> Result<Owned, String> {
        let pointers: Vec<*const u8> = self.sets.values().map(|s| s.as_ptr()).collect();
        let sizes: Vec<usize> = self.sets.values().map(Vec::len).collect();
        let mut out = null();
        // SAFETY: the sets live through the call, which copies them.
        let status = unsafe { CMVideoFormatDescriptionCreateFromH264ParameterSets(null(), sizes.len(), pointers.as_ptr(), sizes.as_ptr(), 4, &mut out) };
        made("CMVideoFormatDescriptionCreateFromH264ParameterSets", status, out)
    }

    fn decode_picture(&mut self, slices: &[(SliceHeader, &[u8])], gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String> {
        let sh = &slices[0].0;
        let pps = self.pps.get(&sh.pps_id).ok_or("missing H.264 PPS")?;
        let sps = self.sps.get(&pps.sps_id).ok_or("missing H.264 SPS")?;
        if !sps.frame_mbs_only || sps.chroma_array_type() != 1 || sps.bit_depth_luma_minus8 != 0 || sps.bit_depth_chroma_minus8 != 0 {
            return Err("only progressive 8-bit 4:2:0 H.264 is decoded by VideoToolbox here".into());
        }
        if sh.first_mb != 0 || slices.iter().any(|(s, _)| s.frame_num != sh.frame_num || s.idr != sh.idr || s.poc_lsb != sh.poc_lsb) {
            return Err("H.264 access unit does not describe one complete frame".into());
        }
        let mut output = Vec::new();
        if self.format.is_none() {
            let format = self.describe()?;
            if !self.session.as_ref().is_some_and(|s| s.accepts(&format)) {
                if !sh.idr {
                    return Err("H.264 format change without an IDR picture".into());
                }
                output.extend(self.dpb.flush());
                self.poc = PocState::default();
                self.session = None;
                self.session = Some(Session::new(&format)?);
                let (w, h) = sps.coded_size();
                crate::info!("video decode: VideoToolbox H.264 profile {} at {w}x{h}", sps.profile_idc);
            }
            self.format = Some(format);
        }
        let (session, format) = (self.session.as_ref().ok_or("no VideoToolbox session")?, self.format.as_ref().ok_or("no H.264 format")?);
        let start = self.dpb.start(sps, sh);
        if !start.inferred.is_empty() {
            return Err("H.264 reference picture gap".into());
        }
        let poc = self.poc.next(sps, sh);
        let mut avcc = Vec::with_capacity(slices.iter().map(|(_, n)| n.len() + 4).sum());
        for (_, nal) in slices {
            avcc.extend_from_slice(&u32::try_from(nal.len()).map_err(|_| "H.264 slice too large")?.to_be_bytes());
            avcc.extend_from_slice(nal);
        }
        let picture = copy_image(&session.decode(format, &mut avcc)?, sps, self.layout, tag)?;
        output.extend(self.dpb.finish(sps, sh, start.id, poc, HardwarePicture { picture, gop }));
        Ok(output)
    }
}

impl HardwareDecoder for Decoder {
    fn decode(&mut self, unit: &[u8], gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String> {
        let mut slices = Vec::new();
        for nal in h264::nal_units(unit) {
            if nal[0] & 0x80 != 0 {
                return Err("H.264 NAL header has its forbidden bit set".into());
            }
            match nal[0] & 0x1f {
                h264::nal::SPS => {
                    let sps = Sps::parse(nal)?;
                    self.keep_set(h264::nal::SPS, sps.id, nal);
                    self.sps.insert(sps.id, sps);
                }
                h264::nal::PPS => {
                    let pps = Pps::parse(nal, &self.sps)?;
                    self.keep_set(h264::nal::PPS, pps.id, nal);
                    self.pps.insert(pps.id, pps);
                }
                h264::nal::SLICE | h264::nal::IDR => slices.push((SliceHeader::parse(nal, &self.sps, &self.pps)?, nal)),
                2..=4 | 19..=21 => return Err("unsupported H.264 slice coding".into()),
                _ => {}
            }
        }
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        self.decode_picture(&slices, gop, tag)
    }

    fn drain(&mut self) -> Vec<HardwarePicture> {
        self.poc = PocState::default();
        self.dpb.flush()
    }
}
