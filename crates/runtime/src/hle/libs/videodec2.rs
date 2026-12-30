//! Videodec2: the system's video decoder that a title feeds itself, one access unit at a time
//! (Ghost of Yotei parses its own raw H.264 movies, `.bsf`, on a "MovieDecoder" thread and
//! hands each access unit to `sceVideodec2Decode`). On hardware the decoder runs on a compute
//! queue the title allocates and writes each picture into a frame buffer the title gives with
//! the call. Here openh264 decodes on the calling thread and the picture is written as linear
//! NV12 (luma rows `pitch` bytes apart, the interleaved chroma after the aligned luma height).
//!
//! The structures are the PS4 library's; Ghost of Yotei's calls fit them (config and memory
//! info 0x48 bytes, compute memory info 0x18, compute config 0x10, output info read at 8, 0x10
//! and 0x18). HEVC is not decoded: its decoder is refused at creation.

use crate::hle::Registry;
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::collections::{HashSet, VecDeque};

const ERROR_API_FAIL: i32 = 0x811D_0100u32 as i32;
const ERROR_STRUCT_SIZE: i32 = 0x811D_0101u32 as i32;
const ERROR_ARGUMENT_POINTER: i32 = 0x811D_0102u32 as i32;
const ERROR_DECODER_INSTANCE: i32 = 0x811D_0103u32 as i32;
const ERROR_FRAME_BUFFER_SIZE: i32 = 0x811D_0106u32 as i32;
const ERROR_FRAME_BUFFER_POINTER: i32 = 0x811D_0107u32 as i32;
const ERROR_ACCESS_UNIT_SIZE: i32 = 0x811D_010Du32 as i32;
const ERROR_ACCESS_UNIT_POINTER: i32 = 0x811D_010Eu32 as i32;
const ERROR_COMPUTE_QUEUE: i32 = 0x811D_0110u32 as i32;
const ERROR_CODEC_TYPE: i32 = 0x811D_0204u32 as i32;
const ERROR_FRAME_WIDTH_HEIGHT: i32 = 0x811D_020Au32 as i32;

const CODEC_AVC: u32 = 1;

/// OrbisVideodec2DecoderConfigInfo / DecoderMemoryInfo sizes (`this_size`), and fields.
const CONFIG_SIZE: u64 = 0x48;
const MEMORY_INFO_SIZE: u64 = 0x48;
const COMPUTE_MEMORY_INFO_SIZE: u64 = 0x18;
mod config {
    pub const CODEC_TYPE: usize = 0x0C;
    pub const MAX_WIDTH: usize = 0x18;
    pub const MAX_HEIGHT: usize = 0x1C;
}
mod memory {
    pub const CPU_SIZE: usize = 0x08;
    pub const GPU_SIZE: usize = 0x18;
    pub const CPU_GPU_SIZE: usize = 0x28;
    pub const MAX_FRAME_BUFFER_SIZE: usize = 0x38;
    pub const FRAME_BUFFER_ALIGNMENT: usize = 0x40;
}
/// OrbisVideodec2InputData: the access unit.
mod input {
    pub const AU_DATA: usize = 0x08;
    pub const AU_SIZE: usize = 0x10;
    pub const PTS: usize = 0x18;
    pub const DTS: usize = 0x20;
    pub const ATTACHED: usize = 0x28;
}
/// OrbisVideodec2AvcPictureInfo: what is known of the picture in an output. (The fields that
/// repeat the stream's own headers past these are left zero.)
mod avc_info {
    pub const SIZE: u64 = 0x78;
    pub const VALID: usize = 0x08;
    pub const PTS: usize = 0x10;
    pub const DTS: usize = 0x18;
    pub const ATTACHED: usize = 0x20;
    pub const IDR: usize = 0x28;
    pub const WIDTH_IN_MBS_MINUS_1: usize = 0x2C;
    pub const HEIGHT_IN_MAP_UNITS_MINUS_1: usize = 0x30;
    pub const FRAME_MBS_ONLY: usize = 0x34;
}
/// OrbisVideodec2FrameBuffer: where the title wants the next picture.
mod frame_buffer {
    pub const BUFFER: usize = 0x08;
    pub const SIZE: usize = 0x10;
    pub const ACCEPTED: usize = 0x18;
}
/// OrbisVideodec2OutputInfo.
mod output {
    pub const SIZE: u64 = 0x38;
    pub const VALID: usize = 0x08;
    pub const ERROR_FRAME: usize = 0x09;
    pub const PICTURE_COUNT: usize = 0x0A;
    pub const CODEC_TYPE: usize = 0x0C;
    pub const WIDTH: usize = 0x10;
    pub const PITCH: usize = 0x14;
    pub const HEIGHT: usize = 0x18;
    pub const BUFFER: usize = 0x20;
    pub const BUFFER_SIZE: usize = 0x28;
    pub const FORMAT: usize = 0x30;
    pub const PITCH_BYTES: usize = 0x34;
}

/// Memory the title is asked to give each decoder and compute queue. The decoder keeps its
/// state on the host, so these are only tokens of the hardware's needs (non-zero: a title sizes
/// its allocations by them).
const WORK_MEMORY: u64 = 64 << 10;
/// Room after each picture for its picture information (as the library leaves it).
const PICTURE_INFO_ROOM: u64 = 0x100;
const FRAME_BUFFER_ALIGNMENT: u32 = 0x100;

/// The frame layout for a picture: (pitch, aligned height, bytes). The decoder writes NV12
/// as two linear GPU textures one after the other, which is how titles sample it: an R8 luma
/// plane of the reported width and height, then the R8G8 chroma plane at half of each. RDNA2
/// linear textures have their rows 256 bytes apart at least, so that is the pitch of both
/// planes (Ghost of Yotei builds its T#s with the library's linear texture layout and checks
/// that the frame buffer holds it: 1920 wide needs a 2048-byte pitch, chroma at 2048 x 1088).
fn layout(width: u32, height: u32) -> (u32, u32, u64) {
    let pitch = width.next_multiple_of(256);
    let rows = height.next_multiple_of(16);
    (pitch, rows, pitch as u64 * rows as u64 * 3 / 2)
}

/// A picture decoded and not yet handed out (pictures come out of the decoder later than
/// their access units when frames are reordered).
struct Picture {
    width: u32,
    height: u32,
    nv12: Vec<u8>,
    unit: Unit,
}

/// What the title gave with an access unit, returned with the picture decoded from it.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
struct Unit {
    pts: u64,
    dts: u64,
    attached: u64,
    idr: bool,
}

/// A picture handed out: the frame buffer it is in, and what its picture information says.
#[derive(Clone, Copy)]
struct Shown {
    buffer: u64,
    width: u32,
    height: u32,
    unit: Unit,
}

/// The last pictures handed out, newest last: a title asks for a picture's information with
/// the output that names its frame buffer.
static SHOWN: Mutex<VecDeque<Shown>> = Mutex::new(VecDeque::new());
/// More than a title's frame buffers, and more than a decoder's pictures held for reordering.
const KEPT: usize = 64;

struct Decoder {
    codec: u32,
    h264: openh264::decoder::Decoder,
    ready: VecDeque<Picture>,
    /// Access units whose pictures are still in the decoder, by their number.
    held: VecDeque<(u64, Unit)>,
    errors: u64,
    /// Access units given, pictures decoded, pictures handed out, frame buffers refused.
    units: u64,
    decoded: u64,
    out: u64,
    refused: u64,
}

// (openh264's decoder is used by one call at a time, under the decoder's lock.)
unsafe impl Send for Decoder {}

/// Decoders created and not deleted, by handle.
static DECODERS: Mutex<Vec<(u64, std::sync::Arc<Mutex<Decoder>>)>> = Mutex::new(Vec::new());
/// Compute queues handed out.
static QUEUES: Mutex<Option<HashSet<u64>>> = Mutex::new(None);

fn decoder(h: u64) -> Option<std::sync::Arc<Mutex<Decoder>>> {
    DECODERS.lock().iter().find(|(x, _)| h != 0 && *x == h).map(|(_, d)| d.clone())
}

/// An H.264 decoder that keeps pictures for reordering until their turn (no forced flush after
/// each access unit: forcing pictures out early breaks streams with B-frame pyramids, as Ghost
/// of Yotei's movies have, eight B-frames deep). `Flush` drains what is left at the end.
fn new_h264() -> Result<openh264::decoder::Decoder, String> {
    use openh264::decoder::{Decoder, DecoderConfig, Flush};
    let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
    Decoder::with_api_config(openh264::OpenH264API::from_source(), config).map_err(|e| format!("{e}"))
}

/// The decoder's planes of one picture.
struct Planes<'a> {
    size: (usize, usize),
    strides: (usize, usize),
    planes: [&'a [u8]; 3],
}

impl openh264::formats::YUVSource for Planes<'_> {
    fn dimensions(&self) -> (usize, usize) {
        self.size
    }
    fn strides(&self) -> (usize, usize, usize) {
        (self.strides.0, self.strides.1, self.strides.1)
    }
    fn y(&self) -> &[u8] {
        self.planes[0]
    }
    fn u(&self) -> &[u8] {
        self.planes[1]
    }
    fn v(&self) -> &[u8] {
        self.planes[2]
    }
}

/// Whether an access unit (Annex B) holds an IDR picture: the kind of its first slice.
fn is_idr(au: &[u8]) -> bool {
    au.windows(4).filter(|w| w[..3] == [0, 0, 1]).map(|w| w[3] & 0x1f).find(|k| matches!(k, 1..=5)) == Some(5)
}

impl Decoder {
    fn new(codec: u32) -> Result<Decoder, String> {
        let h264 = new_h264()?;
        Ok(Decoder { codec, h264, ready: VecDeque::new(), held: VecDeque::new(), errors: 0, units: 0, decoded: 0, out: 0, refused: 0 })
    }

    /// Decodes one access unit. The decoder's own interface is called, not the crate's: it
    /// carries a number with each access unit to the picture that comes out of it, however
    /// much later, and the crate's wrapper does not pass that on.
    fn decode(&mut self, au: &[u8], unit: Unit) -> Result<(), String> {
        self.units += 1;
        self.held.push_back((self.units, unit));
        if self.held.len() > KEPT {
            self.held.pop_front(); // (a unit that gave no picture)
        }
        let mut dst = [std::ptr::null_mut::<u8>(); 3];
        let mut info = openh264_sys2::SBufferInfo { uiInBsTimeStamp: self.units, ..Default::default() };
        // SAFETY: the access unit and both outputs live through the call.
        let state = unsafe { self.h264.raw_api().decode_frame_no_delay(au.as_ptr(), au.len() as i32, dst.as_mut_ptr(), &mut info) };
        if state != 0 {
            return Err(format!("decoding state {state:#x}"));
        }
        self.take(&dst, &info);
        Ok(())
    }

    /// Takes every picture the decoder still holds.
    fn drain(&mut self) {
        let mut left: i32 = 0;
        // SAFETY: the option is an i32.
        unsafe {
            self.h264.raw_api().get_option(openh264_sys2::DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER, (&raw mut left).cast());
        }
        for _ in 0..left {
            let mut dst = [std::ptr::null_mut::<u8>(); 3];
            let mut info = openh264_sys2::SBufferInfo::default();
            // SAFETY: as in `decode`.
            if unsafe { self.h264.raw_api().flush_frame(dst.as_mut_ptr(), &mut info) } != 0 {
                break;
            }
            self.take(&dst, &info);
        }
    }

    /// Queues the picture the decoder reports, if there is one.
    fn take(&mut self, dst: &[*mut u8; 3], info: &openh264_sys2::SBufferInfo) {
        if info.iBufferStatus == 0 || dst.iter().any(|p| p.is_null()) {
            return;
        }
        // SAFETY: a picture is reported, so the system buffer is the union's live member and
        // the planes hold `height` (chroma: half) rows of their strides until the next call.
        let planes = unsafe {
            let b = info.UsrData.sSystemBuffer;
            let (h, ys, cs) = (b.iHeight as usize, b.iStride[0] as usize, b.iStride[1] as usize);
            Planes {
                size: (b.iWidth as usize, h),
                strides: (ys, cs),
                planes: [
                    std::slice::from_raw_parts(dst[0], h * ys),
                    std::slice::from_raw_parts(dst[1], h * cs / 2),
                    std::slice::from_raw_parts(dst[2], h * cs / 2),
                ],
            }
        };
        let number = info.uiOutYuvTimeStamp;
        let unit = self.held.iter().position(|(n, _)| *n == number).and_then(|i| self.held.remove(i)).map(|(_, u)| u).unwrap_or_default();
        let (width, height) = (planes.size.0 as u32, planes.size.1 as u32);
        let (pitch, rows, _) = layout(width, height);
        let nv12 = super::avplayer::decode::nv12(&planes, width, pitch, rows);
        self.decoded += 1;
        self.ready.push_back(Picture { width, height, nv12, unit });
    }

    /// Hands the oldest picture out into the title's frame buffer.
    unsafe fn hand_out(&mut self, fb: *mut u8, out: *mut u8) -> i32 {
        let Some(p) = self.ready.front() else { return 0 };
        unsafe {
            let buf = *(fb.add(frame_buffer::BUFFER) as *const u64);
            let size = *(fb.add(frame_buffer::SIZE) as *const u64);
            if buf == 0 {
                return ERROR_FRAME_BUFFER_POINTER;
            }
            let (pitch, rows, bytes) = layout(p.width, p.height);
            if size < bytes {
                self.refused += 1;
                return ERROR_FRAME_BUFFER_SIZE;
            }
            std::ptr::copy_nonoverlapping(p.nv12.as_ptr(), ::platform::guestspace::host(buf as u64) as *mut u8, bytes as usize);
            *fb.add(frame_buffer::ACCEPTED) = 1;
            *out.add(output::VALID) = 1;
            *out.add(output::ERROR_FRAME) = 0;
            *out.add(output::PICTURE_COUNT) = 1;
            *(out.add(output::CODEC_TYPE) as *mut u32) = self.codec;
            *(out.add(output::WIDTH) as *mut u32) = p.width.next_multiple_of(16);
            *(out.add(output::PITCH) as *mut u32) = pitch;
            *(out.add(output::HEIGHT) as *mut u32) = rows;
            *(out.add(output::BUFFER) as *mut u64) = buf;
            *(out.add(output::BUFFER_SIZE) as *mut u64) = bytes;
            if *(::platform::guestspace::host(out as u64) as *const u64) >= output::SIZE {
                *(out.add(output::FORMAT) as *mut u32) = 0; // NV12
                *(out.add(output::PITCH_BYTES) as *mut u32) = pitch;
            }
            let mut shown = SHOWN.lock();
            shown.retain(|s| s.buffer != buf);
            if shown.len() >= KEPT {
                shown.pop_front();
            }
            shown.push_back(Shown { buffer: buf, width: p.width, height: p.height, unit: p.unit });
        }
        self.ready.pop_front();
        self.out += 1;
        0
    }
}

/// Clears what a decode reports before it decides (no picture, buffer not taken).
unsafe fn clear(fb: *mut u8, out: *mut u8) {
    unsafe {
        *fb.add(frame_buffer::ACCEPTED) = 0;
        *out.add(output::VALID) = 0;
        *out.add(output::PICTURE_COUNT) = 0;
    }
}

sysv! {
    fn sceVideodec2QueryComputeMemoryInfo(info: *mut u8) -> i32 {
        if info.is_null() { return ERROR_ARGUMENT_POINTER; }
        if *(::platform::guestspace::host(info as u64) as *const u64) != COMPUTE_MEMORY_INFO_SIZE { return ERROR_STRUCT_SIZE; }
        *(info.add(0x08) as *mut u64) = WORK_MEMORY;
        *(info.add(0x10) as *mut u64) = 0;
        0
    }
    fn sceVideodec2AllocateComputeQueue(cfg: *const u8, mem: *const u8, queue: *mut u64) -> i32 {
        if cfg.is_null() || mem.is_null() || queue.is_null() { return ERROR_ARGUMENT_POINTER; }
        let h = Box::leak(Box::new(0u64)) as *mut u64 as u64;
        QUEUES.lock().get_or_insert_with(HashSet::new).insert(h);
        *queue = h;
        0
    }
    fn sceVideodec2ReleaseComputeQueue(queue: u64) -> i32 {
        if QUEUES.lock().get_or_insert_with(HashSet::new).remove(&queue) { 0 } else { ERROR_COMPUTE_QUEUE }
    }
    fn sceVideodec2QueryDecoderMemoryInfo(cfg: *const u8, mem: *mut u8) -> i32 {
        if cfg.is_null() || mem.is_null() { return ERROR_ARGUMENT_POINTER; }
        if *(::platform::guestspace::host(cfg as u64) as *const u64) != CONFIG_SIZE || *(::platform::guestspace::host(mem as u64) as *const u64) != MEMORY_INFO_SIZE { return ERROR_STRUCT_SIZE; }
        let (w, h) = (*(cfg.add(config::MAX_WIDTH) as *const i32), *(cfg.add(config::MAX_HEIGHT) as *const i32));
        if w <= 0 || h <= 0 { return ERROR_FRAME_WIDTH_HEIGHT; }
        let (_, _, bytes) = layout(w as u32, h as u32);
        std::ptr::write_bytes(mem.add(8), 0, MEMORY_INFO_SIZE as usize - 8);
        *(mem.add(memory::CPU_SIZE) as *mut u64) = WORK_MEMORY;
        *(mem.add(memory::GPU_SIZE) as *mut u64) = WORK_MEMORY;
        *(mem.add(memory::CPU_GPU_SIZE) as *mut u64) = WORK_MEMORY;
        *(mem.add(memory::MAX_FRAME_BUFFER_SIZE) as *mut u64) = (bytes + PICTURE_INFO_ROOM).next_multiple_of(FRAME_BUFFER_ALIGNMENT as u64);
        *(mem.add(memory::FRAME_BUFFER_ALIGNMENT) as *mut u32) = FRAME_BUFFER_ALIGNMENT;
        0
    }
    fn sceVideodec2CreateDecoder(cfg: *const u8, mem: *const u8, out: *mut u64) -> i32 {
        if cfg.is_null() || mem.is_null() || out.is_null() { return ERROR_ARGUMENT_POINTER; }
        if *(::platform::guestspace::host(cfg as u64) as *const u64) != CONFIG_SIZE || *(::platform::guestspace::host(mem as u64) as *const u64) != MEMORY_INFO_SIZE { return ERROR_STRUCT_SIZE; }
        let codec = *(cfg.add(config::CODEC_TYPE) as *const u32);
        if codec != CODEC_AVC {
            crate::warn!("videodec2: a decoder for codec {codec:#x} (only H.264 is decoded): refused");
            return ERROR_CODEC_TYPE;
        }
        let decoder = match Decoder::new(codec) {
            Ok(d) => d,
            Err(e) => {
                crate::warn!("videodec2: decoder: {e}");
                return ERROR_API_FAIL;
            }
        };
        let (w, h) = (*(cfg.add(config::MAX_WIDTH) as *const i32), *(cfg.add(config::MAX_HEIGHT) as *const i32));
        let d = std::sync::Arc::new(Mutex::new(decoder));
        let handle = Box::leak(Box::new(0u64)) as *mut u64 as u64;
        DECODERS.lock().push((handle, d));
        crate::info!("videodec2: decoder {handle:#x} (H.264 up to {w}x{h}, decoded on the host, NV12 frames)");
        *out = handle;
        0
    }
    fn sceVideodec2DeleteDecoder(h: u64) -> i32 {
        let mut v = DECODERS.lock();
        let Some(i) = v.iter().position(|(x, _)| *x == h) else { return ERROR_DECODER_INSTANCE };
        let (_, d) = v.remove(i);
        let g = d.lock();
        crate::info!("videodec2: decoder {h:#x} deleted: {} access units, {} pictures decoded, {} handed out, {} frame buffers too small, {} decode errors",
            g.units, g.decoded, g.out, g.refused, g.errors);
        0
    }
    fn sceVideodec2Decode(h: u64, inp: *const u8, fb: *mut u8, out: *mut u8) -> i32 {
        let Some(d) = decoder(h) else { return ERROR_DECODER_INSTANCE };
        if inp.is_null() || fb.is_null() || out.is_null() { return ERROR_ARGUMENT_POINTER; }
        clear(fb, out);
        let au = *(inp.add(input::AU_DATA) as *const *const u8);
        let size = *(inp.add(input::AU_SIZE) as *const u64);
        if au.is_null() { return ERROR_ACCESS_UNIT_POINTER; }
        if size == 0 { return ERROR_ACCESS_UNIT_SIZE; }
        let mut g = d.lock();
        let au = std::slice::from_raw_parts(::platform::guestspace::host(au as u64) as *const u8, size as usize);
        let field = |at: usize| *(inp.add(at) as *const u64);
        let unit = Unit { pts: field(input::PTS), dts: field(input::DTS), attached: field(input::ATTACHED), idr: is_idr(au) };
        if let Err(e) = g.decode(au, unit) {
            g.errors += 1;
            if g.errors <= 4 {
                crate::warn!("videodec2: access unit of {size} bytes: {e}");
            }
        }
        g.hand_out(fb, out)
    }
    /// The pictures still held for reordering, one per call, once the title has no more
    /// access units; none left: no picture.
    fn sceVideodec2Flush(h: u64, fb: *mut u8, out: *mut u8) -> i32 {
        let Some(d) = decoder(h) else { return ERROR_DECODER_INSTANCE };
        if fb.is_null() || out.is_null() { return ERROR_ARGUMENT_POINTER; }
        clear(fb, out);
        let mut g = d.lock();
        if g.ready.is_empty() {
            g.drain();
        }
        g.hand_out(fb, out)
    }
    /// Back to the state after creation: held pictures dropped, the next access unit starts a
    /// new stream (a seek or a new movie).
    fn sceVideodec2Reset(h: u64) -> i32 {
        let Some(d) = decoder(h) else { return ERROR_DECODER_INSTANCE };
        let mut g = d.lock();
        g.ready.clear();
        g.held.clear();
        match new_h264() {
            Ok(n) => {
                g.h264 = n;
                0
            }
            Err(_) => ERROR_API_FAIL,
        }
    }
    /// The information of the picture an output holds: the times and the value the title gave
    /// with its access unit (Jak and Daxter: The Lost Frontier shows only pictures whose value
    /// is 0). The second one is the second field's; pictures are whole frames here.
    fn sceVideodec2GetAvcPictureInfo(out: *const u8, first: *mut u8, second: *mut u8) -> i32 {
        if out.is_null() || first.is_null() { return ERROR_ARGUMENT_POINTER; }
        for info in [first, second] {
            if info.is_null() { continue; }
            if *(::platform::guestspace::host(info as u64) as *const u64) != avc_info::SIZE { return ERROR_STRUCT_SIZE; }
            std::ptr::write_bytes(info.add(8), 0, avc_info::SIZE as usize - 8);
        }
        if *out.add(output::VALID) == 0 { return 0; }
        let buffer = *(out.add(output::BUFFER) as *const u64);
        let Some(p) = SHOWN.lock().iter().find(|s| s.buffer == buffer).copied() else { return 0 };
        *first.add(avc_info::VALID) = 1;
        *(first.add(avc_info::PTS) as *mut u64) = p.unit.pts;
        *(first.add(avc_info::DTS) as *mut u64) = p.unit.dts;
        *(first.add(avc_info::ATTACHED) as *mut u64) = p.unit.attached;
        *first.add(avc_info::IDR) = p.unit.idr as u8;
        *(first.add(avc_info::WIDTH_IN_MBS_MINUS_1) as *mut u32) = p.width.div_ceil(16) - 1;
        *(first.add(avc_info::HEIGHT_IN_MAP_UNITS_MINUS_1) as *mut u32) = p.height.div_ceil(16) - 1;
        *first.add(avc_info::FRAME_MBS_ONLY) = 1;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceVideodec2", [
        sceVideodec2QueryComputeMemoryInfo, sceVideodec2AllocateComputeQueue, sceVideodec2ReleaseComputeQueue,
        sceVideodec2QueryDecoderMemoryInfo, sceVideodec2CreateDecoder, sceVideodec2DeleteDecoder,
        sceVideodec2Decode, sceVideodec2Flush, sceVideodec2Reset,
        sceVideodec2GetAvcPictureInfo,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each picture comes out with what was given with its own access unit, and the picture
    /// information of its output says so.
    #[test]
    fn a_picture_keeps_what_came_with_its_access_unit() {
        use openh264::{encoder::Encoder, formats::YUVBuffer};
        const N: u64 = 6;
        let mut enc = Encoder::new().unwrap();
        let mut d = Decoder::new(CODEC_AVC).unwrap();
        for i in 0..N {
            let (w, h) = (64usize, 64usize);
            let yuv = YUVBuffer::from_vec(vec![40 + 20 * i as u8; w * h * 3 / 2], w, h);
            let au = enc.encode(&yuv).unwrap().to_vec();
            assert_eq!(is_idr(&au), i == 0, "unit {i}");
            d.decode(&au, Unit { pts: 100 + i, dts: 50 + i, attached: i % 2, idr: is_idr(&au) }).unwrap();
        }
        d.drain();
        assert_eq!(d.decoded, N);
        let (_, _, bytes) = layout(64, 64);
        for i in 0..N {
            let mut picture = vec![0u8; bytes as usize];
            let mut fb = [0u64; 4];
            fb[1] = picture.as_mut_ptr() as u64;
            fb[2] = bytes;
            let mut out = [0u64; 7];
            out[0] = output::SIZE;
            let mut info = [0u64; 15];
            info[0] = avc_info::SIZE;
            unsafe {
                assert_eq!(d.hand_out(fb.as_mut_ptr().cast(), out.as_mut_ptr().cast()), 0);
                assert_eq!(sceVideodec2GetAvcPictureInfo(out.as_ptr().cast(), info.as_mut_ptr().cast(), std::ptr::null_mut()), 0);
            }
            assert!(picture[0].abs_diff(40 + 20 * i as u8) < 8, "picture {i} is in its place");
            assert_eq!((info[1] & 0xff, info[2], info[3], info[4], info[5] & 0xff), (1, 100 + i, 50 + i, i % 2, (i == 0) as u64), "picture {i}");
        }
    }
}
