//!
//! libSceAvPlayer without a video decoder: a player that plays each source for its real length
//! and shows video black and plays silence.
//!
//! Adding a source reads only the container's header (`mp4`: track sizes, frame counts and
//! durations, no codec data) and logs each path once, to count what a decoder would have to
//! play. The player's event thread reports the source ready; started (by the title, or by
//! itself with auto start or without an event callback, picking the first video and audio
//! streams, as the real library does) it reports playing, and at the end of the stream
//! stopped, unless looping. `GetVideoData[Ex]` gives NV12 frames of video black (Y 16, UV 128) whose time
//! stamps are the stream's presentation times (from 0 again on each loop), on the presentation
//! clock (`Clock`: paused while paused, moved by `JumpToTime`); `GetAudioData` gives the
//! AAC track's samples (`sound`; silence where the host has no decoder) with its time stamps. Frame and audio buffers come from the title's allocator
//! callbacks, as the real library's do, and go back at stop, at the end of the stream and at close.
//!
//! A real decoder replaces the frame contents and keeps the rest. (A source that fails to open,
//! SCE_AVPLAYER_ERROR_OPERATION_FAILED, is fatal to Astro Bot: "VideoPlayer: mp4 initialization
//! faild", then a deliberate null write; a missing or unreadable file therefore plays the fallback
//! length, logged, like a header that does not parse.)

use crate::hle::{Registry, cstr};
use crate::{reg, sysv};
use std::collections::{HashSet, VecDeque};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// SCE_AVPLAYER_ERROR_INVALID_PARAMS; SCE_AVPLAYER_ERROR_OPERATION_FAILED.
const ERROR_INVALID_PARAMS: i32 = 0x806A_0001u32 as i32;
const ERROR_OPERATION_FAILED: i32 = 0x806A_0002u32 as i32;

/// SceAvPlayerEvents: what the player reports through the title's event callback.
const STATE_STOP: u32 = 1;
const STATE_READY: u32 = 2;
const STATE_PLAY: u32 = 3;
const STATE_PAUSE: u32 = 4;
/// A warning: the event's data points to the warning code (an SCE_AVPLAYER_WARNING_* value).
const WARNING_ID: u32 = 0x20;
/// The warning that ends a jump (sceAvPlayerJumpToTime): the frames at the new position are
/// ready. Unity's VideoPlayer waits for it after seeking (15 s, then carries on), holding its
/// video paused until it comes. Queued as the code itself (the high bit tells it from a state
/// event) and delivered as WARNING_ID.
const WARNING_JUMP_COMPLETE: u32 = 0x806A_00A3;

/// SceAvPlayerStreamType as PS5 titles read it: video is 1 (Astro Bot enables the stream whose
/// type is 1 and sizes NV12 frames from its details), not the PS4 SDK's 0. Audio's value is not
/// seen in a title yet; 2 follows the PS4 order (video, audio, timed text) moved up by one.
const STREAM_VIDEO: u32 = 1;
const STREAM_AUDIO: u32 = 2;

/// SceAvPlayerInitData: memory replacement {object, allocate, deallocate, allocate texture,
/// deallocate texture}, file replacement {object, open, close, read at offset, size}, event
/// replacement {object, callback}, debug level, base priority, frame buffers, auto start.
/// SceAvPlayerInitDataEx on PS5 (0x230 bytes; God of War Sons of Sparta's Unity player fills
/// it): its size, then the memory and file callbacks, the event callback, the frame buffers and
/// auto start; thread settings follow from 0x80.
mod init_ex {
    pub const MEMORY: usize = 0x08;
    pub const FILE: usize = 0x30;
    pub const EVENT_OBJECT: usize = 0x58;
    pub const EVENT_CALLBACK: usize = 0x60;
    pub const FRAME_BUFFERS: usize = 0x70;
    pub const AUTO_START: usize = 0x74;
}

mod init {
    pub const MEMORY: usize = 0x00;
    pub const FILE: usize = 0x28;
    pub const EVENT_OBJECT: usize = 0x50;
    pub const EVENT_CALLBACK: usize = 0x58;
    pub const BASE_PRIORITY: usize = 0x64;
    pub const FRAME_BUFFERS: usize = 0x68;
    pub const AUTO_START: usize = 0x6C;
}

/// Audio frames are 1024 samples per channel, signed 16-bit, interleaved.
const AUDIO_FRAME_SAMPLES: u64 = 1024;
/// Audio buffers are sized for the most the real library gives: 8 channels of 32-bit samples.
const AUDIO_BUFFER_BYTES: u64 = 8 * 4 * AUDIO_FRAME_SAMPLES;
/// How far ahead of the clock frames may be taken when the title syncs them itself (sync mode
/// None), as a decoder with that many buffers decoded ahead would give them; audio is taken up
/// to two frames ahead so a title feeding audio output never runs dry.
const AUDIO_LEAD_FRAMES: u64 = 2;

// ---------------------------------------------------------------------------
// The container header

/// Reads an ISO base media (mp4) file's header: the first video and audio tracks' sizes, sample
/// counts and durations. `moov` may come anywhere among the top-level boxes; a fragmented file's
/// `moof` fragments add their samples. Anything malformed is an `Err` (never a panic): the caller
/// then plays `fallback`.
pub mod mp4 {
    /// A file read at offsets.
    pub trait Source {
        fn len(&self) -> u64;
        /// Reads at `off` into `buf`, returning how many bytes came (fewer at the end).
        fn read_at(&self, off: u64, buf: &mut [u8]) -> usize;
    }

    /// A file in memory.
    #[cfg(test)]
    pub struct Bytes<'a>(pub &'a [u8]);

    #[cfg(test)]
    impl Source for Bytes<'_> {
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
        fn read_at(&self, off: u64, buf: &mut [u8]) -> usize {
            let Ok(off) = usize::try_from(off) else { return 0 };
            let Some(src) = self.0.get(off..) else { return 0 };
            let n = src.len().min(buf.len());
            buf[..n].copy_from_slice(&src[..n]);
            n
        }
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Video {
        pub width: u32,
        pub height: u32,
        /// Frames in one play of the stream, and how long they last.
        pub frames: u64,
        pub duration_us: u64,
        pub language: [u8; 4],
        /// H.264 in a sample table (`avc1` with `avcC`): what the decoder reads (`decode`).
        pub avc: Option<std::sync::Arc<Avc>>,
    }

    /// An H.264 track's decoding data: its parameter sets as Annex B NAL units, the length of
    /// each NAL unit's size field in the samples, and the samples in decoding order (file offset,
    /// bytes).
    #[derive(Debug, PartialEq)]
    pub struct Avc {
        pub headers: Vec<u8>,
        pub nal_len: u8,
        pub samples: Vec<(u64, u32)>,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Audio {
        pub channels: u16,
        pub sample_rate: u32,
        pub duration_us: u64,
        pub language: [u8; 4],
        /// AAC in a sample table (`mp4a` with `esds`): what the decoder reads (`sound`).
        pub aac: Option<std::sync::Arc<Aac>>,
    }

    /// An AAC track's decoding data: its format, its packets in order (file offset, bytes), and
    /// the samples before the sound's start (the encoder's delay, from the edit list).
    #[derive(Debug, PartialEq)]
    pub struct Aac {
        pub format: crate::audio_decode::Format,
        pub packets: Vec<(u64, u32)>,
        pub skip: u64,
    }

    #[derive(Clone, Debug, PartialEq)]
    pub struct Media {
        pub video: Option<Video>,
        pub audio: Option<Audio>,
        /// One play of the source: the longest stream.
        pub duration_us: u64,
    }

    /// What a source plays when its header cannot be read: 5 s of 1920x1080 video at 30 fps.
    pub fn fallback() -> Media {
        Media {
            video: Some(Video { width: 1920, height: 1080, frames: 150, duration_us: 5_000_000, language: [0; 4], avc: None }),
            audio: None,
            duration_us: 5_000_000,
        }
    }

    /// Frame rate assumed for a video track with a duration but no sample table.
    const DEFAULT_FPS: u64 = 30;
    /// The most of a box read into memory (`moov`, `moof`).
    const MAX_BOX: u64 = 64 << 20;
    /// The most top-level boxes walked (a fragmented file has two per fragment).
    const MAX_TOP_BOXES: usize = 1 << 20;
    const MAX_DIM: u32 = 16384;

    type R<T> = Result<T, String>;

    fn be16(b: &[u8], o: usize) -> R<u16> {
        b.get(o..o + 2).map(|x| u16::from_be_bytes([x[0], x[1]])).ok_or_else(|| "short box".into())
    }
    fn be32(b: &[u8], o: usize) -> R<u32> {
        b.get(o..o + 4).map(|x| u32::from_be_bytes([x[0], x[1], x[2], x[3]])).ok_or_else(|| "short box".into())
    }
    fn be64(b: &[u8], o: usize) -> R<u64> {
        Ok((be32(b, o)? as u64) << 32 | be32(b, o + 4)? as u64)
    }

    /// The child boxes of `b`: (type, payload). A box that runs past its parent is an error.
    fn children(b: &[u8]) -> R<Vec<([u8; 4], &[u8])>> {
        let mut v = Vec::new();
        let mut o = 0usize;
        while o + 8 <= b.len() {
            let size = be32(b, o)? as u64;
            let typ: [u8; 4] = b[o + 4..o + 8].try_into().unwrap();
            let (hdr, size) = match size {
                0 => (8, (b.len() - o) as u64),
                1 => (16, be64(b, o + 8)?),
                s => (8, s),
            };
            if size < hdr || size > (b.len() - o) as u64 {
                return Err(format!("box '{}' overruns its parent", String::from_utf8_lossy(&typ)));
            }
            v.push((typ, &b[o + hdr as usize..o + size as usize]));
            o += size as usize;
        }
        Ok(v)
    }

    fn child<'a>(b: &'a [u8], typ: &[u8; 4]) -> R<Option<&'a [u8]>> {
        Ok(children(b)?.into_iter().find(|(t, _)| t == typ).map(|(_, p)| p))
    }

    /// (version, payload after the full-box header).
    fn full(b: &[u8]) -> R<(u8, u32, &[u8])> {
        let vf = be32(b, 0)?;
        Ok(((vf >> 24) as u8, vf & 0xFF_FFFF, &b[4..]))
    }

    /// Timescale and duration of an mvhd or mdhd.
    fn header_time(b: &[u8]) -> R<(u32, u64)> {
        let (v, _, p) = full(b)?;
        if v == 1 { Ok((be32(p, 16)?, be64(p, 20)?)) } else { Ok((be32(p, 8)?, be32(p, 12)? as u64)) }
    }

    #[derive(Default, Debug)]
    struct Track {
        id: u32,
        handler: [u8; 4],
        timescale: u32,
        duration: u64,
        language: [u8; 4],
        width: u32,
        height: u32,
        channels: u16,
        rate: u32,
        samples: u64,
        ticks: u64,
        default_duration: u32,
        /// `avcC` (a video track's first sample entry), and the sample table: sizes (`stsz`),
        /// chunk offsets (`stco`/`co64`), samples per chunk (`stsc`: first chunk, count).
        avcc: Option<Vec<u8>>,
        sizes: Vec<u32>,
        chunks: Vec<u64>,
        per_chunk: Vec<(u32, u32)>,
        /// An `mp4a` entry's ES descriptor, the ticks of its packets (`stts`'s first), and the edit
        /// list's start in the track, in ticks.
        esds: Option<Vec<u8>>,
        packet_ticks: u32,
        edit_start: u64,
    }

    /// The `avcC` record as Annex B parameter sets and the NAL size length.
    fn avc_headers(c: &[u8]) -> R<(Vec<u8>, u8)> {
        let nal_len = (c.get(4).ok_or("short avcC")? & 3) + 1;
        let mut out = Vec::new();
        let mut o = 5;
        for _ in 0..2 {
            let n = *c.get(o).ok_or("short avcC")? as usize & if out.is_empty() { 0x1F } else { 0xFF };
            o += 1;
            for _ in 0..n {
                let len = be16(c, o)? as usize;
                let nal = c.get(o + 2..o + 2 + len).ok_or("short avcC")?;
                out.extend_from_slice(&[0, 0, 0, 1]);
                out.extend_from_slice(nal);
                o += 2 + len;
            }
        }
        Ok((out, nal_len))
    }

    /// The channels an AAC track's ES descriptor states (its decoder configuration's channel
    /// configuration). The sound entry's own count is 2 in many files whatever the track has.
    pub(super) fn aac_channels(esds: &[u8]) -> Option<u16> {
        // (A descriptor: its tag, its length in 7-bit groups, its content.)
        fn open(b: &[u8], tag: u8) -> Option<&[u8]> {
            let (&t, mut rest) = b.split_first()?;
            while let Some((&l, r)) = rest.split_first() {
                rest = r;
                if l & 0x80 == 0 {
                    return (t == tag).then_some(rest);
                }
            }
            None
        }
        let es = open(esds, 3)?;
        let flags = *es.get(2)?;
        let mut at = 3 + if flags & 0x80 != 0 { 2 } else { 0 };
        if flags & 0x40 != 0 {
            at += 1 + *es.get(at)? as usize;
        }
        at += if flags & 0x20 != 0 { 2 } else { 0 };
        let config = open(open(es.get(at..)?, 4)?.get(13..)?, 5)?;
        let bits = config.iter().take(8).fold(0u64, |a, &b| a << 8 | b as u64) << (8 * (8 - config.len().min(8)));
        // 5 bits object type (31: 6 more), 4 bits rate (15: 24 more), 4 bits channels.
        let mut at = if bits >> 59 == 31 { 11 } else { 5 };
        at += if bits << at >> 60 == 15 { 28 } else { 4 };
        match bits << at >> 60 {
            n @ 1..=6 => Some(n as u16),
            7 => Some(8),
            _ => None,
        }
    }

    /// The track's samples (file offset, bytes) from its sample table.
    fn sample_places(t: &Track) -> Option<Vec<(u64, u32)>> {
        let mut out = Vec::with_capacity(t.sizes.len());
        let mut next = 0usize;
        for (ci, &base) in t.chunks.iter().enumerate() {
            let chunk = ci as u32 + 1;
            let per = t.per_chunk.iter().rev().find(|&&(first, _)| first <= chunk)?.1;
            let mut off = base;
            for _ in 0..per {
                let &size = t.sizes.get(next)?;
                out.push((off, size));
                off += size as u64;
                next += 1;
            }
        }
        (next == t.sizes.len() && !out.is_empty()).then_some(out)
    }

    fn track(trak: &[u8]) -> R<Track> {
        let mut t = Track::default();
        if let Some(tkhd) = child(trak, b"tkhd")? {
            let (v, _, p) = full(tkhd)?;
            let (id, wh) = if v == 1 { (be32(p, 16)?, 84) } else { (be32(p, 8)?, 72) };
            t.id = id;
            t.width = be32(p, wh)? >> 16;
            t.height = be32(p, wh + 4)? >> 16;
        }
        if let Some(elst) = child(trak, b"edts")?.map(|e| child(e, b"elst")).transpose()?.flatten() {
            let (v, _, p) = full(elst)?;
            if be32(p, 0)? > 0 {
                // (Negative: an empty edit, not a start in the track.)
                let at = if v == 1 { be64(p, 12)? as i64 } else { be32(p, 8)? as i32 as i64 };
                t.edit_start = at.max(0) as u64;
            }
        }
        let mdia = child(trak, b"mdia")?.ok_or("track without mdia")?;
        let mdhd = child(mdia, b"mdhd")?.ok_or("track without mdhd")?;
        (t.timescale, t.duration) = header_time(mdhd)?;
        let (v, _, p) = full(mdhd)?;
        let lang = be16(p, if v == 1 { 28 } else { 16 })?;
        if lang != 0 && lang != 0x7FFF {
            for i in 0..3 {
                t.language[i] = ((lang >> (10 - 5 * i)) & 0x1F) as u8 + 0x60;
            }
        }
        if let Some(hdlr) = child(mdia, b"hdlr")? {
            let (_, _, p) = full(hdlr)?;
            t.handler = p.get(4..8).ok_or("short hdlr")?.try_into().unwrap();
        }
        let Some(stbl) = child(mdia, b"minf")?.map(|m| child(m, b"stbl")).transpose()?.flatten() else { return Ok(t) };
        if let Some(stsd) = child(stbl, b"stsd")? {
            let (_, _, p) = full(stsd)?;
            if be32(p, 0)? > 0 {
                // The first sample entry (a box): visual or audio fields after its 8-byte header.
                let e = children(&p[4..])?.into_iter().next().ok_or("empty stsd")?.1;
                match &t.handler {
                    b"vide" => {
                        let (w, h) = (be16(e, 24)? as u32, be16(e, 26)? as u32);
                        if w != 0 && h != 0 {
                            (t.width, t.height) = (w, h);
                        }
                        // (The visual sample entry's fields take 78 bytes; its boxes follow.)
                        if &p[8..12] == b"avc1" || &p[8..12] == b"avc3" {
                            if let Some(rest) = e.get(78..) {
                                t.avcc = child(rest, b"avcC").ok().flatten().map(|c| c.to_vec());
                            }
                        }
                    }
                    b"soun" => {
                        t.channels = be16(e, 16)?;
                        t.rate = be32(e, 24)? >> 16;
                        // (The sound entry's fields take 28 bytes, 44 in QuickTime's version 1.)
                        let boxes = if be16(e, 8)? == 1 { 44 } else { 28 };
                        if &p[8..12] == b"mp4a" {
                            if let Some(rest) = e.get(boxes..) {
                                t.esds = child(rest, b"esds").ok().flatten().and_then(|c| c.get(4..)).map(|c| c.to_vec());
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        if &t.handler == b"vide" && t.avcc.is_some() || t.esds.is_some() {
            if let Some(stsz) = child(stbl, b"stsz")? {
                let (_, _, p) = full(stsz)?;
                let (fixed, n) = (be32(p, 0)?, be32(p, 4)? as usize);
                t.sizes = if fixed != 0 { vec![fixed; n] } else { (0..n).map(|i| be32(p, 8 + 4 * i)).collect::<R<_>>()? };
            }
            if let Some(stco) = child(stbl, b"stco")? {
                let (_, _, p) = full(stco)?;
                t.chunks = (0..be32(p, 0)? as usize).map(|i| be32(p, 4 + 4 * i).map(u64::from)).collect::<R<_>>()?;
            } else if let Some(co64) = child(stbl, b"co64")? {
                let (_, _, p) = full(co64)?;
                t.chunks = (0..be32(p, 0)? as usize).map(|i| be64(p, 4 + 8 * i)).collect::<R<_>>()?;
            }
            if let Some(stsc) = child(stbl, b"stsc")? {
                let (_, _, p) = full(stsc)?;
                t.per_chunk = (0..be32(p, 0)? as usize).map(|i| Ok((be32(p, 4 + 12 * i)?, be32(p, 8 + 12 * i)?))).collect::<R<_>>()?;
            }
        }
        if let Some(stts) = child(stbl, b"stts")? {
            let (_, _, p) = full(stts)?;
            let n = be32(p, 0)? as usize;
            for i in 0..n {
                let (count, delta) = (be32(p, 4 + 8 * i)? as u64, be32(p, 8 + 8 * i)? as u64);
                if i == 0 {
                    t.packet_ticks = delta as u32;
                }
                t.samples = t.samples.saturating_add(count);
                t.ticks = t.ticks.saturating_add(count.saturating_mul(delta));
            }
        }
        Ok(t)
    }

    /// Adds a `moof`'s samples to its tracks.
    fn fragment(moof: &[u8], tracks: &mut [Track]) -> R<()> {
        for (typ, traf) in children(moof)? {
            if &typ != b"traf" {
                continue;
            }
            let tfhd = child(traf, b"tfhd")?.ok_or("traf without tfhd")?;
            let (_, flags, p) = full(tfhd)?;
            let id = be32(p, 0)?;
            let Some(t) = tracks.iter_mut().find(|t| t.id == id) else { continue };
            let mut o = 4 + if flags & 1 != 0 { 8 } else { 0 } + if flags & 2 != 0 { 4 } else { 0 };
            let default = if flags & 8 != 0 { o += 4; be32(p, o - 4)? } else { t.default_duration };
            for (typ, trun) in children(traf)? {
                if &typ != b"trun" {
                    continue;
                }
                let (_, f, p) = full(trun)?;
                let count = be32(p, 0)? as u64;
                let mut o = 4 + if f & 1 != 0 { 4 } else { 0 } + if f & 4 != 0 { 4 } else { 0 };
                let per = [0x100, 0x200, 0x400, 0x800].iter().filter(|&&b| f & b != 0).count() * 4;
                if f & 0x100 != 0 {
                    if per as u64 * count > p.len() as u64 {
                        return Err("trun overruns its box".into());
                    }
                    for _ in 0..count {
                        t.ticks = t.ticks.saturating_add(be32(p, o)? as u64);
                        o += per;
                    }
                } else {
                    t.ticks = t.ticks.saturating_add(count.saturating_mul(default as u64));
                }
                t.samples = t.samples.saturating_add(count);
            }
        }
        Ok(())
    }

    fn read_box(src: &dyn Source, off: u64, len: u64, what: &str) -> R<Vec<u8>> {
        if len > MAX_BOX {
            return Err(format!("{what} of {len} bytes is too large"));
        }
        let mut v = vec![0; len as usize];
        if src.read_at(off, &mut v) != v.len() {
            return Err(format!("{what} is cut short"));
        }
        Ok(v)
    }

    fn us(ticks: u64, timescale: u32) -> u64 {
        (ticks as u128 * 1_000_000 / timescale.max(1) as u128).min(u64::MAX as u128) as u64
    }

    pub fn parse(src: &dyn Source) -> R<Media> {
        let len = src.len();
        let mut moov = None;
        let mut moofs = Vec::new();
        let mut off = 0u64;
        for _ in 0..MAX_TOP_BOXES {
            if off + 8 > len {
                break;
            }
            let mut h = [0u8; 16];
            let got = src.read_at(off, &mut h);
            if got < 8 {
                break;
            }
            let typ: [u8; 4] = h[4..8].try_into().unwrap();
            let (hdr, size) = match be32(&h, 0)? {
                0 => (8, len - off),
                1 if got >= 16 => (16, be64(&h, 8)?),
                1 => break,
                s => (8, s as u64),
            };
            if size < hdr {
                return Err(format!("top-level box '{}' has size {size}", String::from_utf8_lossy(&typ)));
            }
            // A box past the end of the file (often a cut-short mdat) ends the walk.
            let end = off.checked_add(size).filter(|&e| e <= len);
            match &typ {
                b"moov" => moov = Some(read_box(src, off + hdr, end.ok_or("moov is cut short")? - off - hdr, "moov")?),
                b"moof" => {
                    if let Some(e) = end {
                        moofs.push(read_box(src, off + hdr, e - off - hdr, "moof")?);
                    }
                }
                _ => {}
            }
            let Some(e) = end else { break };
            off = e;
        }
        let moov = moov.ok_or("no moov box")?;
        let (movie_scale, mut movie_duration) = header_time(child(&moov, b"mvhd")?.ok_or("no mvhd")?)?;
        let mut tracks = Vec::new();
        for (typ, b) in children(&moov)? {
            if &typ == b"trak" {
                tracks.push(track(b)?);
            }
        }
        if let Some(mvex) = child(&moov, b"mvex")? {
            for (typ, b) in children(mvex)? {
                match &typ {
                    b"mehd" => {
                        let (v, _, p) = full(b)?;
                        let d = if v == 1 { be64(p, 0)? } else { be32(p, 0)? as u64 };
                        movie_duration = movie_duration.max(d);
                    }
                    b"trex" => {
                        let (_, _, p) = full(b)?;
                        let id = be32(p, 0)?;
                        if let Some(t) = tracks.iter_mut().find(|t| t.id == id) {
                            t.default_duration = be32(p, 8)?;
                        }
                    }
                    _ => {}
                }
            }
        }
        for m in &moofs {
            fragment(m, &mut tracks)?;
        }
        let movie_us = us(movie_duration, movie_scale);
        let track_us = |t: &Track| if t.ticks > 0 { us(t.ticks, t.timescale) } else if t.duration > 0 { us(t.duration, t.timescale) } else { movie_us };
        let video = match tracks.iter().find(|t| &t.handler == b"vide") {
            None => None,
            Some(t) => {
                if t.width == 0 || t.height == 0 || t.width > MAX_DIM || t.height > MAX_DIM {
                    return Err(format!("video size {}x{}", t.width, t.height));
                }
                let d = track_us(t);
                if d == 0 {
                    return Err("video track without a duration".into());
                }
                let frames = if t.samples > 0 { t.samples } else { (d * DEFAULT_FPS).div_ceil(1_000_000).max(1) };
                // (Undecodable or inconsistent: played black, as before.)
                let avc = t.avcc.as_deref().and_then(|c| avc_headers(c).ok()).zip(sample_places(t)).map(|((headers, nal_len), samples)| std::sync::Arc::new(Avc { headers, nal_len, samples }));
                Some(Video { width: t.width, height: t.height, frames, duration_us: d, language: t.language, avc })
            }
        };
        let audio = match tracks.iter().find(|t| &t.handler == b"soun") {
            None => None,
            Some(t) => {
                let rate = if t.rate != 0 { t.rate } else { t.timescale };
                let channels = if let Some(n) = t.esds.as_deref().and_then(aac_channels) { n } else if t.channels != 0 { t.channels.min(8) } else { 2 };
                let d = track_us(t);
                if rate == 0 || d == 0 {
                    return Err("audio track without a rate or duration".into());
                }
                let samples = |ticks: u64| ticks as u128 * rate as u128 / t.timescale.max(1) as u128;
                // (Any other packet length is not AAC-LC or HE-AAC: silence, as before.)
                let aac = t.esds.clone().zip(sample_places(t)).filter(|_| matches!(samples(t.packet_ticks as u64), 1024 | 2048)).map(|(descriptor, packets)| {
                    let format = crate::audio_decode::Format { channels: channels as u32, rate, packet_samples: samples(t.packet_ticks as u64) as u32, descriptor };
                    std::sync::Arc::new(Aac { format, packets, skip: samples(t.edit_start) as u64 })
                });
                Some(Audio { channels, sample_rate: rate, duration_us: d, language: t.language, aac })
            }
        };
        if video.is_none() && audio.is_none() {
            return Err("no video or audio track".into());
        }
        let duration_us = video.as_ref().map_or(0, |v| v.duration_us).max(audio.as_ref().map_or(0, |a| a.duration_us));
        Ok(Media { video, audio, duration_us })
    }
}

// ---------------------------------------------------------------------------
// The presentation clock and the frame schedule

/// Where a playing source is: microseconds of playback, frozen while paused.
#[derive(Clone, Copy, Debug, Default)]
pub struct Clock {
    base_us: u64,
    running_since: Option<u64>,
}

impl Clock {
    pub fn start(now_us: u64) -> Clock {
        Clock { base_us: 0, running_since: Some(now_us) }
    }
    pub fn elapsed(&self, now_us: u64) -> u64 {
        self.base_us + self.running_since.map_or(0, |s| now_us.saturating_sub(s))
    }
    pub fn pause(&mut self, now_us: u64) {
        self.base_us = self.elapsed(now_us);
        self.running_since = None;
    }
    pub fn resume(&mut self, now_us: u64) {
        if self.running_since.is_none() {
            self.running_since = Some(now_us);
        }
    }
    pub fn seek(&mut self, to_us: u64, now_us: u64) {
        self.base_us = to_us;
        if self.running_since.is_some() {
            self.running_since = Some(now_us);
        }
    }
}

/// One stream's frames on the clock: `per_loop` frames spread evenly over `span_us`, the stream
/// starting over every `period_us` (the source's length) when looping.
#[derive(Clone, Copy, Debug)]
pub struct Schedule {
    pub per_loop: u64,
    pub span_us: u64,
    pub period_us: u64,
}

impl Schedule {
    /// Frame `k`'s time stamp in its stream (from 0 on each loop), µs.
    pub fn stamp(&self, k: u64) -> u64 {
        ((k % self.per_loop) as u128 * self.span_us as u128 / self.per_loop as u128) as u64
    }
    /// When frame `k` is due on the clock, µs.
    pub fn due(&self, k: u64) -> u64 {
        (k / self.per_loop).saturating_mul(self.period_us).saturating_add(self.stamp(k))
    }
    /// The latest frame due at `t` (the last frame of a play holds until the play ends).
    pub fn latest(&self, t: u64) -> u64 {
        let period = self.period_us.max(1);
        let (lp, within) = (t / period, t % period);
        let idx = if within >= self.span_us { self.per_loop - 1 } else { (within as u128 * self.per_loop as u128 / self.span_us.max(1) as u128) as u64 };
        lp * self.per_loop + idx.min(self.per_loop - 1)
    }
    /// The next frame to hand out at clock `t`, given `next` (the first not yet handed out):
    /// `ahead_us` > 0 hands frames out in order up to that far ahead of the clock (the title
    /// syncs them); 0 hands out the latest due frame, skipping late ones (the player syncs).
    /// `None` when no frame is due, or the stream has ended (`looping` false).
    pub fn take(&self, t: u64, next: &mut u64, ahead_us: u64, looping: bool) -> Option<u64> {
        let k = if ahead_us > 0 {
            (self.due(*next) <= t.saturating_add(ahead_us)).then_some(*next)?
        } else {
            let k = self.latest(t);
            (k >= *next).then_some(k)?
        };
        if !looping && k >= self.per_loop {
            return None;
        }
        *next = k + 1;
        Some(k)
    }
}

// ---------------------------------------------------------------------------
// The player

/// The place in a source of `duration_us` after `elapsed_us` of playback.
fn position_ms(elapsed_us: u64, duration_us: u64, looping: bool) -> u64 {
    (if looping && duration_us > 0 { elapsed_us % duration_us } else { elapsed_us.min(duration_us) }) / 1000
}

fn now_us() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

fn align(v: u32, a: u32) -> u32 {
    v.div_ceil(a) * a
}

/// Buffers allocated through the title's callbacks and not yet given back (across players).
static LIVE_BUFFERS: AtomicI64 = AtomicI64::new(0);

#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Idle,
    Ready,
    Playing,
    Paused,
    /// Played to the end (not looping).
    Ended,
}

/// The title's buffers for the frames being handed out (the texture or memory callbacks'
/// blocks), each handed out in turn.
#[derive(Default)]
struct Buffers {
    video: Vec<u64>,
    audio: Vec<u64>,
    turn: [usize; 2],
}

struct Inner {
    /// Events to deliver; `None` once the player is closed (its event thread then exits).
    queue: Option<VecDeque<u32>>,
    media: Option<mp4::Media>,
    enabled: [bool; 2],
    looping: bool,
    /// Sync mode None: the title syncs frames to its own clock.
    title_syncs: bool,
    state: State,
    clock: Clock,
    next: [u64; 2],
    /// A jump happened: the frame at the new position is handed out even while paused.
    seek_frame: [bool; 2],
    bufs: Buffers,
    /// The source's bytes for the decoder (None: not found among the game's files).
    data: Option<(String, Data)>,
    /// The video's decoder while playing.
    dec: Option<Arc<decode::Stream>>,
    /// The sound's decoder while playing.
    sound: Option<Arc<sound::Stream>>,
}

struct Player {
    event_object: u64,
    callback: u64,
    memory: [u64; 5],
    file: [u64; 5],
    auto_start: bool,
    framebuffers: u32,
    inner: Mutex<Inner>,
    cv: Condvar,
}

impl Player {
    fn post(&self, inner: &mut Inner, events: &[u32]) {
        if self.callback == 0 {
            return;
        }
        if let Some(q) = inner.queue.as_mut() {
            q.extend(events);
            self.cv.notify_one();
        }
    }

    /// The streams of the source, by index: video first, then audio.
    fn streams(media: &mp4::Media) -> Vec<u32> {
        let mut v = Vec::new();
        if media.video.is_some() {
            v.push(STREAM_VIDEO);
        }
        if media.audio.is_some() {
            v.push(STREAM_AUDIO);
        }
        v
    }

    /// The schedule of the video (slot 0) or audio (slot 1) stream.
    fn schedule(media: &mp4::Media, slot: usize) -> Option<Schedule> {
        let period_us = media.duration_us.max(1);
        match slot {
            0 => media.video.as_ref().map(|v| Schedule { per_loop: v.frames.max(1), span_us: v.duration_us, period_us }),
            _ => media.audio.as_ref().map(|a| {
                let per_loop = (a.duration_us as u128 * a.sample_rate as u128).div_ceil(AUDIO_FRAME_SAMPLES as u128 * 1_000_000).max(1) as u64;
                Schedule { per_loop, span_us: (per_loop as u128 * AUDIO_FRAME_SAMPLES as u128 * 1_000_000 / a.sample_rate as u128) as u64, period_us }
            }),
        }
    }

    /// NV12 layout of the video frames: (pitch, aligned width, aligned height, bytes). The pitch
    /// is aligned to 256 bytes, a linear texture's row alignment on the GPU: titles read a
    /// frame as a linear 8-bit texture `pitch` wide, whose rows the GPU takes 256-byte aligned
    /// (an 880-wide video at a 64-aligned 896 pitch read as rows 1024 apart: a sheared picture).
    fn layout(v: &mp4::Video) -> (u32, u32, u32, u64) {
        let (pitch, w, h) = (align(v.width, 256), align(v.width, 16), align(v.height, 16));
        (pitch, w, h, pitch as u64 * h as u64 * 3 / 2)
    }

    /// Allocates and fills the buffers for playing `media` (on the calling guest thread; no lock
    /// held, the allocator being the title's code).
    fn allocate(&self, media: &mp4::Media, enabled: [bool; 2]) -> Buffers {
        let mut b = Buffers::default();
        let [obj, alloc, _, alloc_tex, _] = self.memory;
        let n = self.framebuffers.clamp(2, 16) as usize;
        if let (Some(v), true) = (&media.video, enabled[0]) {
            let (pitch, _, h, size) = Self::layout(v);
            if alloc_tex == 0 {
                crate::warn!("avplayer: no texture allocator: no video frames");
            }
            for _ in 0..if alloc_tex != 0 { n } else { 0 } {
                let p = unsafe { crate::hle::call_guest(alloc_tex, &[obj, 0x100, size]) };
                if p == 0 {
                    crate::warn!("avplayer: the title's texture allocator gave no {size:#x} bytes");
                    break;
                }
                LIVE_BUFFERS.fetch_add(1, Ordering::Relaxed);
                crate::info!("avplayer: frame buffer {p:#x}+{size:#x} (pitch {pitch}, {h} rows)");
                let luma = pitch as usize * h as usize;
                unsafe {
                    std::ptr::write_bytes(::platform::guestspace::host(p as u64) as *mut u8, 16, luma);
                    std::ptr::write_bytes((::platform::guestspace::host(p as u64) as *mut u8).add(luma), 128, size as usize - luma);
                }
                b.video.push(p);
            }
        }
        if media.audio.is_some() && enabled[1] {
            if alloc == 0 {
                crate::warn!("avplayer: no allocator: no audio frames");
            }
            for _ in 0..if alloc != 0 { 2 * n } else { 0 } {
                let p = unsafe { crate::hle::call_guest(alloc, &[obj, 0x10, AUDIO_BUFFER_BYTES]) };
                if p == 0 {
                    crate::warn!("avplayer: the title's allocator gave no {AUDIO_BUFFER_BYTES:#x} bytes");
                    break;
                }
                LIVE_BUFFERS.fetch_add(1, Ordering::Relaxed);
                unsafe { std::ptr::write_bytes(::platform::guestspace::host(p as u64) as *mut u8, 0, AUDIO_BUFFER_BYTES as usize) };
                b.audio.push(p);
            }
        }
        b
    }

    /// Gives buffers back to the title's allocator (on the calling guest thread, no lock held).
    fn free(&self, b: Buffers, why: &str) {
        let [obj, _, dealloc, _, dealloc_tex] = self.memory;
        let n = b.video.len() + b.audio.len();
        if n == 0 {
            return;
        }
        for p in b.video {
            unsafe { crate::hle::call_guest(dealloc_tex, &[obj, p]) };
        }
        for p in b.audio {
            unsafe { crate::hle::call_guest(dealloc, &[obj, p]) };
        }
        let live = LIVE_BUFFERS.fetch_sub(n as i64, Ordering::Relaxed) - n as i64;
        crate::info!("avplayer: {why}: gave back {n} buffers ({live} live)");
    }

    /// Starts playing from the beginning.
    fn start(&self) -> i32 {
        let (media, enabled) = {
            let mut g = self.inner.lock().unwrap();
            let Some(media) = g.media.clone() else { return ERROR_OPERATION_FAILED };
            if matches!(g.state, State::Playing | State::Paused) {
                return 0;
            }
            if g.enabled == [false, false] {
                // (The title enabled no stream: play them all rather than nothing.)
                g.enabled = [media.video.is_some(), media.audio.is_some()];
                crate::debug!("avplayer: started with no stream enabled; playing all");
            }
            (media, g.enabled)
        };
        let bufs = self.allocate(&media, enabled);
        let old = {
            let mut g = self.inner.lock().unwrap();
            g.dec = match (&media.video, &g.data, enabled[0]) {
                (Some(v), Some((name, data)), true) => v.avc.as_ref().map(|avc| {
                    let (pitch, _, h, _) = Self::layout(v);
                    Arc::new(decode::Stream::start(name.clone(), data.clone(), avc.clone(), v.width, pitch, h))
                }),
                _ => None,
            };
            g.sound = match (&media.audio, &g.data, enabled[1]) {
                (Some(a), Some((name, data)), true) => {
                    let blocks = Self::schedule(&media, 1).map_or(1, |s| s.per_loop);
                    a.aac.as_ref().map(|aac| Arc::new(sound::Stream::start(name.clone(), data.clone(), aac.clone(), blocks)))
                }
                _ => None,
            };
            g.state = State::Playing;
            g.clock = Clock::start(now_us());
            g.next = [0, 0];
            self.post(&mut g, &[STATE_PLAY]);
            std::mem::replace(&mut g.bufs, bufs)
        };
        self.free(old, "restart");
        0
    }

    /// Stops (by request, `Ended` at the end of the stream) and gives the buffers back.
    fn stop(&self, to: State, why: &str) {
        let bufs = {
            let mut g = self.inner.lock().unwrap();
            if !matches!(g.state, State::Playing | State::Paused) {
                return;
            }
            g.state = to;
            g.dec = None;
            g.sound = None;
            self.post(&mut g, &[STATE_STOP]);
            std::mem::take(&mut g.bufs)
        };
        self.free(bufs, why);
    }

    /// The next frame of stream `kind` due now, with its buffer: (buffer, time stamp µs, media,
    /// a video's picture; without one the buffer stays black). `None` too while the decoder has
    /// no new picture for it: a title takes frames until there are none, so an old picture handed
    /// out as a new one, by a decoder slower than the video, kept it in that loop for good
    /// (SAROS's render thread at its opening movie: 33 ms a picture, one due every 17).
    fn frame(&self, kind: usize) -> Option<(u64, u64, mp4::Media, Option<Arc<Vec<u8>>>)> {
        let mut g = self.inner.lock().unwrap();
        // A jump while paused still shows the frame at the new position, once (players decode
        // it at once, so a paused video shows where it was moved to: Unity's VideoPlayer
        // prepares by starting, pausing, jumping to 0 and waiting for that frame).
        let seeked = std::mem::take(&mut g.seek_frame[kind]);
        if !g.enabled[kind] || !(g.state == State::Playing || seeked && g.state == State::Paused) {
            return None;
        }
        let media = g.media.clone()?;
        let s = Self::schedule(&media, kind)?;
        let n = if kind == 0 { g.bufs.video.len() } else { g.bufs.audio.len() };
        if n == 0 {
            return None;
        }
        let ahead = match kind {
            0 if g.title_syncs => s.due(n as u64).saturating_sub(s.due(0)),
            0 => 0,
            _ => s.due(AUDIO_LEAD_FRAMES),
        };
        let t = g.clock.elapsed(now_us());
        let looping = g.looping;
        let mut next = g.next[kind];
        let k = if seeked && g.state == State::Paused {
            // (The frame at the paused clock, due or not.)
            (looping || next < s.per_loop).then_some(next)?
        } else {
            s.take(t, &mut next, ahead, looping)?
        };
        if seeked && g.state == State::Paused {
            next = k + 1;
        }
        let got = if kind == 0 { g.dec.as_ref().map(|d| d.frame(k)) } else { g.sound.as_ref().map(|d| d.block(k)) };
        let picture = match got {
            Some(decode::Got::Picture(f)) => Some(f),
            Some(decode::Got::Later) => {
                // (Still due, and still owed after a jump.)
                g.seek_frame[kind] = seeked;
                return None;
            }
            Some(decode::Got::Failed) | None => None,
        };
        g.next[kind] = next;
        let turn = g.bufs.turn[kind];
        g.bufs.turn[kind] = (turn + 1) % n;
        let buf = if kind == 0 { g.bufs.video[turn] } else { g.bufs.audio[turn] };
        Some((buf, s.stamp(k), media, picture))
    }
}

/// Players handed out, by the opaque handle the title passes back.
static PLAYERS: Mutex<Vec<(u64, Arc<Player>)>> = Mutex::new(Vec::new());
/// Source paths seen, each logged once.
static SOURCES: Mutex<Option<HashSet<String>>> = Mutex::new(None);

fn player(h: u64) -> Option<Arc<Player>> {
    PLAYERS.lock().unwrap().iter().find(|(x, _)| h != 0 && *x == h).map(|(_, p)| p.clone())
}

guest! {
/// A player's event thread (a guest thread, as on hardware, so the callback runs with guest TLS
/// and may call back into the player): delivers queued events in order, and ends the stream when
/// its time is up, until the player closes.
unsafe extern "sysv64" fn event_thread(arg: u64, _unused: u64) -> u64 {
    let p = unsafe { Arc::from_raw(::platform::guestspace::host(arg as u64) as *const Player) };
    loop {
        let mut g = p.inner.lock().unwrap();
        let ev = loop {
            let Some(q) = g.queue.as_mut() else { return 0 };
            if let Some(e) = q.pop_front() {
                break Some(e);
            }
            // Playing to an end: wake when it comes.
            let end = match (&g.media, g.state, g.looping) {
                (Some(m), State::Playing, false) => Some(m.duration_us.saturating_sub(g.clock.elapsed(now_us()))),
                _ => None,
            };
            match end {
                Some(0) => break None,
                Some(us) => g = p.cv.wait_timeout(g, std::time::Duration::from_micros(us)).unwrap().0,
                None => g = p.cv.wait(g).unwrap(),
            }
        };
        drop(g);
        match ev {
            Some(ev) => {
                crate::debug!("avplayer: event {ev:#x} to {:#x}", p.callback);
                if ev & 0x8000_0000 != 0 {
                    // (The code stays where the callback reads it for the whole call.)
                    let code = Box::new(ev);
                    let data = &*code as *const u32 as u64;
                    unsafe { crate::hle::call_guest(p.callback, &[p.event_object, WARNING_ID as u64, 0, data]) };
                } else {
                    unsafe { crate::hle::call_guest(p.callback, &[p.event_object, ev as u64, 0, 0]) };
                }
            }
            None => p.stop(State::Ended, "end of stream"),
        }
    }
}
}

/// Where a source's bytes are among the game's files, for the decoder: the path as given, else
/// under /app0 (titles name sources relative to their package, and read them through their own
/// file callbacks).
fn source_data(path: &str) -> Option<Data> {
    use crate::hle::kernel::fs::{guest_meta, Found};
    source_tries(path).into_iter().find_map(|t| match guest_meta(&t) {
        Some((Found::Host(h), m)) if !m.is_dir => Some(Data::Host(h)),
        Some((Found::Zar(a, node), m)) if !m.is_dir => Some(Data::Zar(a, node)),
        _ => None,
    })
}

/// A source the game's files don't have, read whole through the title's file callbacks (it
/// names a file inside its own archive: RE Requiem's title movie), on the title's thread; at
/// most `TITLE_BYTES_MAX`.
const TITLE_BYTES_MAX: u64 = 1 << 30;
fn title_bytes(p: &Player, path: &str) -> Option<Data> {
    if p.file[1..].contains(&0) {
        return None;
    }
    let c = std::ffi::CString::new(path).ok()?;
    let r = unsafe { crate::hle::call_guest(p.file[1], &[p.file[0], c.as_ptr() as u64]) } as i32;
    if r < 0 {
        return None;
    }
    let size = unsafe { crate::hle::call_guest(p.file[4], &[p.file[0]]) };
    let mut v = Vec::new();
    if size > 0 && size <= TITLE_BYTES_MAX {
        v = vec![0u8; size as usize];
        let mut n = 0usize;
        while n < v.len() {
            let len = (v.len() - n).min(1 << 20) as u64;
            let r = unsafe { crate::hle::call_guest(p.file[3], &[p.file[0], v[n..].as_mut_ptr() as u64, n as u64, len]) } as i32;
            if r <= 0 {
                break;
            }
            n += (r as usize).min(len as usize);
        }
        v.truncate(n);
    }
    unsafe { crate::hle::call_guest(p.file[2], &[p.file[0]]) };
    (v.len() as u64 == size && size > 0).then(|| {
        crate::info!("avplayer: '{path}' read through the title's file callbacks ({size} bytes)");
        Data::Bytes(Arc::new(v))
    })
}

/// The guest paths a source may be at, in order.
fn source_tries(path: &str) -> Vec<String> {
    // (A URL form of the same name: "file://../../../<project>/Content/Movies/...".)
    let path = path.strip_prefix("file://").unwrap_or(path);
    let mut tries = vec![path.to_string()];
    if !path.starts_with('/') {
        tries.push(format!("/app0/{path}"));
        // Relative to the engine's own folder (Unreal Engine titles name movies
        // "../../../<project>/Content/Movies/..." from /app0/<engine>/Binaries/PS5): the same
        // file from the game's root, which the climb out of a deeper folder reaches.
        let mut rest = path;
        while let Some(r) = rest.strip_prefix("../").or_else(|| rest.strip_prefix("./")) {
            rest = r;
        }
        if rest.len() != path.len() {
            tries.push(format!("/app0/{rest}"));
        }
    }
    tries
}

/// The source's header, through the title's file callbacks when it gave them, else the game's
/// files; the fallback when it cannot be read.
fn read_media(p: &Player, path: &str) -> mp4::Media {
    struct HostFile(std::fs::File, u64);
    impl mp4::Source for HostFile {
        fn len(&self) -> u64 {
            self.1
        }
        fn read_at(&self, off: u64, buf: &mut [u8]) -> usize {
            use std::io::{Read, Seek, SeekFrom};
            let mut f = &self.0;
            if f.seek(SeekFrom::Start(off)).is_err() {
                return 0;
            }
            let mut n = 0;
            while n < buf.len() {
                match f.read(&mut buf[n..]) {
                    Ok(0) | Err(_) => break,
                    Ok(k) => n += k,
                }
            }
            n
        }
    }
    struct ArchiveFile(Arc<dsconfig::zar::Archive>, u32, u64);
    impl mp4::Source for ArchiveFile {
        fn len(&self) -> u64 {
            self.2
        }
        fn read_at(&self, off: u64, buf: &mut [u8]) -> usize {
            self.0.read_at(self.1, off, buf).unwrap_or(0)
        }
    }
    /// The title's file replacement: {object, open, close, read at offset, size}.
    struct TitleFile([u64; 5], u64);
    impl mp4::Source for TitleFile {
        fn len(&self) -> u64 {
            self.1
        }
        fn read_at(&self, off: u64, buf: &mut [u8]) -> usize {
            let mut n = 0;
            while n < buf.len() {
                let len = (buf.len() - n).min(1 << 20) as u64;
                let r = unsafe { crate::hle::call_guest(self.0[3], &[self.0[0], buf[n..].as_mut_ptr() as u64, off + n as u64, len]) } as i32;
                if r <= 0 {
                    break;
                }
                n += (r as usize).min(len as usize);
            }
            n
        }
    }
    let parsed = if p.file[1] != 0 {
        let c = std::ffi::CString::new(path).unwrap_or_default();
        let r = unsafe { crate::hle::call_guest(p.file[1], &[p.file[0], c.as_ptr() as u64]) } as i32;
        if r < 0 {
            Err(format!("the title's open failed ({r:#x})"))
        } else {
            let size = unsafe { crate::hle::call_guest(p.file[4], &[p.file[0]]) };
            let m = mp4::parse(&TitleFile(p.file, size));
            unsafe { crate::hle::call_guest(p.file[2], &[p.file[0]]) };
            m
        }
    } else {
        match crate::hle::kernel::fs::guest_meta(path) {
            Some((crate::hle::kernel::fs::Found::Host(h), m)) if !m.is_dir => match std::fs::File::open(&h) {
                Ok(f) => mp4::parse(&HostFile(f, m.size)),
                Err(e) => Err(format!("open {}: {e}", h.display())),
            },
            Some((crate::hle::kernel::fs::Found::Zar(a, node), m)) if !m.is_dir => mp4::parse(&ArchiveFile(a, node, m.size)),
            _ => Err("not found".into()),
        }
    };
    match parsed {
        Ok(m) => m,
        Err(e) => {
            crate::warn!("avplayer: '{path}': {e}; playing 5 s of 30 fps video instead");
            mp4::fallback()
        }
    }
}

unsafe fn wr<T: Copy>(base: *mut u8, off: usize, v: T) {
    unsafe { (base.add(off) as *mut T).write_unaligned(v) }
}

/// SceAvPlayerStreamDetails (16 bytes) for a stream.
unsafe fn details(d: *mut u8, media: &mp4::Media, kind: u32) {
    unsafe {
        std::ptr::write_bytes(d, 0, 16);
        match (kind, &media.video, &media.audio) {
            (STREAM_VIDEO, Some(v), _) => {
                let (_, w, h, _) = Player::layout(v);
                wr(d, 0, w);
                wr(d, 4, h);
                wr(d, 8, v.width as f32 / v.height as f32);
                wr(d, 12, v.language);
            }
            (STREAM_AUDIO, _, Some(a)) => {
                wr(d, 0, a.channels);
                wr(d, 4, a.sample_rate);
                wr(d, 8, 0u32);
                wr(d, 12, a.language);
            }
            _ => {}
        }
    }
}

/// Writes a video frame's SceAvPlayerFrameInfo (`ex` false) or SceAvPlayerFrameInfoEx.
unsafe fn video_info(info: *mut u8, ex: bool, buf: u64, stamp_us: u64, v: &mp4::Video) {
    let (pitch, w, h, _) = Player::layout(v);
    unsafe {
        std::ptr::write_bytes(info, 0, if ex { 0x68 } else { 0x28 });
        wr(info, 0, buf);
        wr(info, 0x10, stamp_us / 1000);
        let d = info.add(0x18);
        wr(d, 0, w);
        wr(d, 4, h);
        wr(d, 8, 1.0f32);
        wr(d, 12, v.language);
        if ex {
            wr(d, 0x14, 0u32);
            wr(d, 0x18, pitch - v.width);
            wr(d, 0x1C, 0u32);
            wr(d, 0x20, h - v.height);
            wr(d, 0x24, pitch);
            wr(d, 0x28, 8u8);
            wr(d, 0x29, 8u8);
        }
    }
}

fn get_video(h: u64, info: *mut u8, ex: bool) -> bool {
    if info.is_null() {
        return false;
    }
    let Some(p) = player(h) else { return false };
    let Some((buf, stamp, media, picture)) = p.frame(0) else { return false };
    let Some(v) = &media.video else { return false };
    if let Some(f) = picture {
        let size = Player::layout(v).3 as usize;
        unsafe { std::ptr::copy_nonoverlapping(f.as_ptr(), ::platform::guestspace::host(buf as u64) as *mut u8, size.min(f.len())) };
    }
    unsafe { video_info(info, ex, buf, stamp, v) };
    true
}

/// A player's settings from its init data (`sceAvPlayerInit`, `sceAvPlayerInitEx`).
struct Settings {
    memory: [u64; 5],
    file: [u64; 5],
    event_object: u64,
    callback: u64,
    auto_start: bool,
    framebuffers: u32,
    priority: i32,
}

/// A player with its event thread: its handle.
fn new_player(s: Settings) -> u64 {
    let p = Arc::new(Player {
        event_object: s.event_object,
        callback: s.callback,
        memory: s.memory,
        file: s.file,
        auto_start: s.auto_start,
        framebuffers: s.framebuffers,
        inner: Mutex::new(Inner {
            queue: Some(VecDeque::new()),
            media: None,
            enabled: [false; 2],
            looping: false,
            title_syncs: false,
            state: State::Idle,
            clock: Clock::default(),
            next: [0; 2],
            seek_frame: [false; 2],
            bufs: Buffers::default(),
            data: None,
            dec: None,
            sound: None,
        }),
        cv: Condvar::new(),
    });
    // (The file callbacks count only when all four are given.)
    let mut p = p;
    if p.file[1..].contains(&0) {
        Arc::get_mut(&mut p).unwrap().file = [0; 5];
    }
    let prio = s.priority;
    // The event thread delivers events and ends streams on time.
    let t = crate::thread::new_thread("SceAvPlayer", event_thread as *const () as u64,
        Arc::into_raw(p.clone()) as u64, 1 << 20, if prio > 0 { prio } else { 700 });
    if let Err(e) = crate::thread::spawn(t) {
        crate::warn!("avplayer: event thread: {e}");
    }
    // An opaque, unique, never-dereferenced block per player.
    let h = Box::leak(Box::new([0u64; 4])) as *mut [u64; 4] as u64;
    crate::info!("avplayer: player {h:#x} (H.264 video and AAC sound decoded; events to {:#x}, auto start {}, {} frame buffers, {} file callbacks)",
        p.callback, p.auto_start, p.framebuffers, if p.file[1] != 0 { "title" } else { "no" });
    PLAYERS.lock().unwrap().push((h, p));
    h
}

sysv! {
    fn sceAvPlayerInit(data: *const u8) -> u64 {
        if data.is_null() {
            return 0;
        }
        let rd = |o: usize| unsafe { (data.add(o) as *const u64).read_unaligned() };
        let rd32 = |o: usize| unsafe { (data.add(o) as *const u32).read_unaligned() };
        let five = |o: usize| [rd(o), rd(o + 8), rd(o + 16), rd(o + 24), rd(o + 32)];
        new_player(Settings {
            memory: five(init::MEMORY),
            file: five(init::FILE),
            event_object: rd(init::EVENT_OBJECT),
            callback: rd(init::EVENT_CALLBACK),
            auto_start: unsafe { *data.add(init::AUTO_START) } != 0,
            framebuffers: rd32(init::FRAME_BUFFERS),
            priority: rd32(init::BASE_PRIORITY) as i32,
        })
    }
    /// The same from a SceAvPlayerInitDataEx (`init_ex`), the handle written to `out`.
    fn sceAvPlayerInitEx(data: *const u8, out: *mut u64) -> i32 {
        if data.is_null() || out.is_null() {
            return ERROR_INVALID_PARAMS;
        }
        let rd = |o: usize| unsafe { (data.add(o) as *const u64).read_unaligned() };
        let rd32 = |o: usize| unsafe { (data.add(o) as *const u32).read_unaligned() };
        let five = |o: usize| [rd(o), rd(o + 8), rd(o + 16), rd(o + 24), rd(o + 32)];
        *out = new_player(Settings {
            memory: five(init_ex::MEMORY),
            file: five(init_ex::FILE),
            event_object: rd(init_ex::EVENT_OBJECT),
            callback: rd(init_ex::EVENT_CALLBACK),
            auto_start: unsafe { *data.add(init_ex::AUTO_START) } != 0,
            framebuffers: rd32(init_ex::FRAME_BUFFERS),
            priority: 0,
        });
        0
    }
    /// The library's own log lines go to the title's callback: it writes none.
    fn sceAvPlayerSetLogCallback(callback: u64, object: u64) -> i32 { 0 }
    /// Streaming bandwidth for network sources: files only here, accepted.
    fn sceAvPlayerSetAvailableBandwidth(h: u64, bandwidth: u32) -> i32 {
        if player(h).is_some() { 0 } else { ERROR_INVALID_PARAMS }
    }
    fn sceAvPlayerPostInit(h: u64, data: *const u8) -> i32 {
        if player(h).is_none() { return ERROR_INVALID_PARAMS; }
        0
    }
    fn sceAvPlayerAddSource(h: u64, path: *const u8) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        if path.is_null() { return ERROR_INVALID_PARAMS; }
        let s = cstr(path).to_string();
        let media = read_media(&p, &s);
        if SOURCES.lock().unwrap().get_or_insert_with(HashSet::new).insert(s.clone()) {
            let v = media.video.as_ref().map(|v| format!("{}x{} {} frames", v.width, v.height, v.frames)).unwrap_or("no video".into());
            let a = media.audio.as_ref().map(|a| format!("{} ch {} Hz{}", a.channels, a.sample_rate, if a.aac.is_some() { " AAC" } else { " (not AAC in a sample table: silent)" })).unwrap_or("no audio".into());
            let d = match media.video.as_ref().map(|v| v.avc.is_some()) {
                Some(true) => "H.264 video decoded",
                Some(false) => "video not H.264 in a sample table: black",
                None => "no video",
            };
            crate::info!("avplayer: source '{s}': {:.3} s, {v}, {a} ({d})", media.duration_us as f64 / 1e6);
        }
        let data = source_data(&s).or_else(|| title_bytes(&p, &s)).map(|d| (s.clone(), d));
        if data.is_none() && media.video.as_ref().is_some_and(|v| v.avc.is_some()) {
            crate::warn!("avplayer: '{s}' not found among the game's files: its video plays black");
        }
        p.stop(State::Idle, "new source");
        let auto = {
            let mut g = p.inner.lock().unwrap();
            g.media = Some(media.clone());
            g.data = data;
            g.enabled = [false; 2];
            g.state = State::Ready;
            p.post(&mut g, &[STATE_READY]);
            // With auto start, or with no callback to start it, the player starts itself on the
            // first video and audio streams.
            if p.auto_start || p.callback == 0 {
                g.enabled = [media.video.is_some(), media.audio.is_some()];
                true
            } else {
                false
            }
        };
        if auto {
            p.start();
        }
        0
    }
    /// A source by its details ({const char* uri; u32 length; ...}): files (uri type 0) only.
    fn sceAvPlayerAddSourceEx(h: u64, uri_type: u32, details: *const u8) -> i32 {
        if details.is_null() { return ERROR_INVALID_PARAMS; }
        let name = *(::platform::guestspace::host(details as u64) as *const *const u8);
        let len = *(details.add(8) as *const u32) as usize;
        if name.is_null() { return ERROR_INVALID_PARAMS; }
        if uri_type != 0 {
            crate::warn!("avplayer: source of uri type {uri_type} (not a file): refused");
            return ERROR_OPERATION_FAILED;
        }
        let bytes = std::slice::from_raw_parts(name, len);
        let path = bytes.split(|&b| b == 0).next().unwrap_or(&[]).to_vec();
        let mut c = path;
        c.push(0);
        sceAvPlayerAddSource(h, c.as_ptr())
    }
    fn sceAvPlayerClose(h: u64) -> i32 {
        let p = {
            let mut v = PLAYERS.lock().unwrap();
            let Some(i) = v.iter().position(|(x, _)| *x == h) else { return ERROR_INVALID_PARAMS };
            v.swap_remove(i).1
        };
        let bufs = {
            let mut g = p.inner.lock().unwrap();
            // The event thread exits; not joined (Close may come from inside the callback).
            g.queue = None;
            g.state = State::Idle;
            g.dec = None;
            g.sound = None;
            p.cv.notify_one();
            std::mem::take(&mut g.bufs)
        };
        p.free(bufs, "close");
        // (The handle's block stays: a late call with the old handle finds no player.)
        0
    }
    fn sceAvPlayerIsActive(h: u64) -> bool {
        player(h).is_some_and(|p| matches!(p.inner.lock().unwrap().state, State::Playing | State::Paused))
    }
    fn sceAvPlayerGetVideoDataEx(h: u64, info: *mut u8) -> bool { get_video(h, info, true) }
    fn sceAvPlayerGetVideoData(h: u64, info: *mut u8) -> bool { get_video(h, info, false) }
    fn sceAvPlayerGetAudioData(h: u64, info: *mut u8) -> bool {
        if info.is_null() { return false; }
        let Some(p) = player(h) else { return false };
        let Some((buf, stamp, media, block)) = p.frame(1) else { return false };
        let Some(a) = &media.audio else { return false };
        unsafe {
            let to = ::platform::guestspace::host(buf as u64) as *mut u8;
            match block {
                Some(b) => std::ptr::copy_nonoverlapping(b.as_ptr(), to, b.len().min(AUDIO_BUFFER_BYTES as usize)),
                // (The buffer may hold an earlier block.)
                None => std::ptr::write_bytes(to, 0, AUDIO_BUFFER_BYTES as usize),
            }
            std::ptr::write_bytes(info, 0, 0x28);
            wr(info, 0, buf);
            wr(info, 0x10, stamp / 1000);
            let d = info.add(0x18);
            wr(d, 0, a.channels);
            wr(d, 4, a.sample_rate);
            wr(d, 8, (AUDIO_FRAME_SAMPLES * a.channels as u64 * 2) as u32);
            wr(d, 12, a.language);
        }
        true
    }
    fn sceAvPlayerStreamCount(h: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let g = p.inner.lock().unwrap();
        g.media.as_ref().map_or(0, |m| Player::streams(m).len() as i32)
    }
    fn sceAvPlayerGetStreamInfo(h: u64, stream: u32, info: *mut u8) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        if info.is_null() { return ERROR_INVALID_PARAMS; }
        let g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return ERROR_OPERATION_FAILED };
        let Some(&kind) = Player::streams(m).get(stream as usize) else { return ERROR_INVALID_PARAMS };
        let d = match kind { STREAM_VIDEO => m.video.as_ref().map_or(0, |v| v.duration_us), _ => m.audio.as_ref().map_or(0, |a| a.duration_us) };
        // SceAvPlayerStreamInfo on PS5 is 0x20 bytes: type, details, duration (ms); Astro Bot
        // keeps it in a 0x20-byte stack slot under its stack guard (the PS4 SDK's start time
        // after the duration would overwrite that).
        unsafe {
            std::ptr::write_bytes(info, 0, 0x20);
            wr(info, 0, kind);
            details(info.add(8), m, kind);
            wr(info, 0x18, d / 1000);
        }
        0
    }
    /// SceAvPlayerStreamInfoEx on PS5 (0x68 bytes, its size first): the type at 8, the details at
    /// 0x10 (as `details`, and for video the frame rate as a double at 0x40), the duration in
    /// milliseconds at 0x60. Unity reads those to size its video texture and count frames.
    fn sceAvPlayerGetStreamInfoEx(h: u64, stream: u32, info: *mut u8) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        if info.is_null() { return ERROR_INVALID_PARAMS; }
        let g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return ERROR_OPERATION_FAILED };
        let Some(&kind) = Player::streams(m).get(stream as usize) else { return ERROR_INVALID_PARAMS };
        let d = match kind { STREAM_VIDEO => m.video.as_ref().map_or(0, |v| v.duration_us), _ => m.audio.as_ref().map_or(0, |a| a.duration_us) };
        unsafe {
            std::ptr::write_bytes(info.add(8), 0, 0x60);
            wr(info, 8, kind);
            details(info.add(0x10), m, kind);
            if let (STREAM_VIDEO, Some(v)) = (kind, &m.video) && v.duration_us != 0 {
                wr(info, 0x40, v.frames as f64 * 1e6 / v.duration_us as f64);
            }
            wr(info, 0x60, d / 1000);
        }
        0
    }
    /// Switches from one stream to another of the same kind: the source's streams are one video
    /// and one audio, so there is no other to switch to; a valid pair is accepted.
    fn sceAvPlayerChangeStream(h: u64, old: u32, new: u32) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return ERROR_OPERATION_FAILED };
        let s = Player::streams(m);
        if old as usize >= s.len() || new as usize >= s.len() || s[old as usize] != s[new as usize] { return ERROR_INVALID_PARAMS; }
        0
    }
    fn sceAvPlayerEnableStream(h: u64, stream: u32) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let mut g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return ERROR_OPERATION_FAILED };
        let Some(&kind) = Player::streams(m).get(stream as usize) else { return ERROR_INVALID_PARAMS };
        g.enabled[if kind == STREAM_VIDEO { 0 } else { 1 }] = true;
        0
    }
    /// As the console: 0 and the stream isn't played, an error for a stream or player that isn't there.
    fn sceAvPlayerDisableStream(h: u64, stream: u32) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let mut g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return ERROR_OPERATION_FAILED };
        let Some(&kind) = Player::streams(m).get(stream as usize) else { return ERROR_INVALID_PARAMS };
        g.enabled[if kind == STREAM_VIDEO { 0 } else { 1 }] = false;
        0
    }
    fn sceAvPlayerStart(h: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        p.start()
    }
    fn sceAvPlayerStop(h: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        p.stop(State::Idle, "stop");
        0
    }
    fn sceAvPlayerPause(h: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let mut g = p.inner.lock().unwrap();
        if g.state == State::Playing {
            g.clock.pause(now_us());
            g.state = State::Paused;
            p.post(&mut g, &[STATE_PAUSE]);
        }
        0
    }
    fn sceAvPlayerResume(h: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let mut g = p.inner.lock().unwrap();
        if g.state == State::Paused {
            g.clock.resume(now_us());
            g.state = State::Playing;
            p.post(&mut g, &[STATE_PLAY]);
            p.cv.notify_one();
        }
        0
    }
    fn sceAvPlayerSetLooping(h: u64, on: u32) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        p.inner.lock().unwrap().looping = on & 0xFF != 0;
        p.cv.notify_one();
        0
    }
    fn sceAvPlayerSetTrickSpeed(h: u64, speed: i32) -> i32 { if player(h).is_some() { 0 } else { ERROR_INVALID_PARAMS } }
    /// As the console: where playback is, in milliseconds of the source; 0 without a player or source.
    fn sceAvPlayerCurrentTime(h: u64) -> u64 {
        let Some(p) = player(h) else { return 0 };
        let g = p.inner.lock().unwrap();
        let Some(m) = &g.media else { return 0 };
        position_ms(g.clock.elapsed(now_us()), m.duration_us, g.looping)
    }
    fn sceAvPlayerJumpToTime(h: u64, ms: u64) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        let mut g = p.inner.lock().unwrap();
        let Some(m) = g.media.clone() else { return ERROR_OPERATION_FAILED };
        let to = ms.saturating_mul(1000).min(m.duration_us);
        g.clock.seek(to, now_us());
        for kind in 0..2 {
            if let Some(s) = Player::schedule(&m, kind) {
                g.next[kind] = s.latest(to);
                g.seek_frame[kind] = true;
            }
        }
        p.post(&mut g, &[WARNING_JUMP_COMPLETE]);
        p.cv.notify_one();
        0
    }
    fn sceAvPlayerSetAvSyncMode(h: u64, mode: u32) -> i32 {
        let Some(p) = player(h) else { return ERROR_INVALID_PARAMS };
        p.inner.lock().unwrap().title_syncs = mode == 1;
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAvPlayer", [
        sceAvPlayerInit, sceAvPlayerPostInit, sceAvPlayerAddSource, sceAvPlayerClose, sceAvPlayerIsActive,
        sceAvPlayerGetVideoDataEx, sceAvPlayerGetVideoData, sceAvPlayerGetAudioData, sceAvPlayerStreamCount,
        sceAvPlayerGetStreamInfo, sceAvPlayerEnableStream, sceAvPlayerCurrentTime, sceAvPlayerDisableStream, sceAvPlayerStart, sceAvPlayerStop, sceAvPlayerPause,
        sceAvPlayerResume, sceAvPlayerSetLooping, sceAvPlayerSetTrickSpeed, sceAvPlayerJumpToTime,
        sceAvPlayerSetAvSyncMode, sceAvPlayerInitEx, sceAvPlayerSetLogCallback, sceAvPlayerSetAvailableBandwidth,
        sceAvPlayerAddSourceEx, sceAvPlayerGetStreamInfoEx, sceAvPlayerChangeStream,
    ]);
}

// ---------------------------------------------------------------------------
// H.264 decoding

/// Where a source's bytes are, for the decoder's own thread (not the title's file callbacks,
/// which run guest code).
#[derive(Clone)]
pub enum Data {
    Host(std::path::PathBuf),
    Zar(Arc<dsconfig::zar::Archive>, u32),
    /// Read whole through the title's file callbacks (a source inside the title's own archive).
    Bytes(Arc<Vec<u8>>),
}

/// A movie's sound: its AAC track decoded ahead on a thread of its own.
pub mod sound {
    use super::{decode::{read, Got}, mp4, Data, AUDIO_FRAME_SAMPLES};
    use crate::audio_decode::Aac;
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};

    /// Blocks (of `AUDIO_FRAME_SAMPLES`) decoded ahead of the one the title last took: 0.3 s.
    const AHEAD: usize = 16;
    /// Packets decoded and dropped ahead of a jump's place: AAC blocks overlap their neighbours.
    const WARM_PACKETS: u64 = 2;

    #[derive(Default)]
    struct Q {
        /// Blocks decoded, in order, the first of them number `first`.
        ready: VecDeque<Arc<Vec<u8>>>,
        first: u64,
        /// Blocks were dropped for a jump: the decoder starts again at `first`.
        jump: bool,
        stop: bool,
        failed: bool,
    }

    pub struct Stream {
        q: Arc<(Mutex<Q>, Condvar)>,
    }

    impl Stream {
        /// Decodes `aac` from `data`; each play of it gives `per_loop` blocks.
        pub fn start(name: String, data: Data, aac: Arc<mp4::Aac>, per_loop: u64) -> Stream {
            let q = Arc::new((Mutex::new(Q::default()), Condvar::new()));
            let q2 = q.clone();
            let _ = std::thread::Builder::new().name("avplayer-sound".into()).spawn(move || {
                if let Err(e) = run(&q2, &data, &aac, per_loop.max(1)) {
                    crate::warn!("avplayer: the sound of '{name}' stopped: {e}; silence from here");
                    q2.0.lock().unwrap().failed = true;
                }
            });
            Stream { q }
        }

        /// Block `k`'s samples (signed 16-bit, interleaved); never waits.
        pub fn block(&self, k: u64) -> Got {
            let (m, cv) = &*self.q;
            let mut g = m.lock().unwrap();
            if k < g.first || k > g.first + g.ready.len() as u64 {
                g.ready.clear();
                g.first = k;
                g.jump = true;
            }
            while g.first < k {
                g.ready.pop_front();
                g.first += 1;
            }
            let got = match g.ready.pop_front() {
                Some(b) => {
                    g.first += 1;
                    Got::Picture(b)
                }
                None if g.failed => Got::Failed,
                None => Got::Later,
            };
            cv.notify_all();
            got
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            self.q.0.lock().unwrap().stop = true;
            self.q.1.notify_all();
        }
    }

    fn run(q: &(Mutex<Q>, Condvar), data: &Data, aac: &mp4::Aac, per_loop: u64) -> Result<(), String> {
        let (m, cv) = q;
        let channels = aac.format.channels as usize;
        let per_packet = aac.format.packet_samples as u64;
        let block = AUDIO_FRAME_SAMPLES as usize * channels;
        let (mut file, mut packet) = (None, Vec::new());
        // `place`: the block to start at anew (the first, a jump's, the next play's first); `made`:
        // the next block's number; `next`: the next packet; `pcm`: samples decoded and not given
        // yet; `skip`: samples per channel still to leave out before them.
        let mut place = Some(0u64);
        let mut dec = Aac::new(&aac.format)?;
        let (mut made, mut next, mut pcm, mut skip) = (0u64, 0usize, Vec::<i16>::new(), 0usize);
        let mut errors = 0;
        loop {
            {
                let mut g = m.lock().unwrap();
                while !g.stop && !g.jump && g.ready.len() >= AHEAD {
                    g = cv.wait(g).unwrap();
                }
                if g.stop {
                    return Ok(());
                }
                if std::mem::take(&mut g.jump) {
                    place = Some(g.first);
                }
            }
            if let Some(k) = place.take() {
                let at = k % per_loop * AUDIO_FRAME_SAMPLES + aac.skip;
                let from = (at / per_packet).saturating_sub(WARM_PACKETS);
                (made, next, skip) = (k, from as usize, (at - from * per_packet) as usize);
                pcm.clear();
                dec = Aac::new(&aac.format)?;
            }
            while pcm.len() < block {
                let Some(&(off, len)) = aac.packets.get(next) else {
                    pcm.resize(block, 0);
                    break;
                };
                packet.resize(len as usize, 0);
                read(data, &mut file, off, &mut packet)?;
                next += 1;
                let had = pcm.len();
                if let Err(e) = dec.decode(&packet, &mut pcm) {
                    // (Its time stays, silent.)
                    pcm.truncate(had);
                    pcm.resize(had + per_packet as usize * channels, 0);
                    errors += 1;
                    if errors <= 4 {
                        crate::warn!("avplayer: sound packet {}: {e}", next - 1);
                    }
                }
                let left_out = (skip * channels).min(pcm.len());
                pcm.drain(..left_out);
                skip -= left_out / channels;
            }
            let bytes: Vec<u8> = pcm.drain(..block).flat_map(i16::to_le_bytes).collect();
            let mut g = m.lock().unwrap();
            if g.stop || g.jump {
                continue;
            }
            g.ready.push_back(Arc::new(bytes));
            drop(g);
            made += 1;
            if made % per_loop == 0 {
                place = Some(made);
            }
        }
    }
}

pub mod decode {
    use super::{mp4, Data};
    use crate::video_decode::{Decoder, Layout};
    use std::collections::VecDeque;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::Instant;

    /// Frames decoded ahead of the one the title last took.
    const AHEAD: usize = 8;

    struct Q {
        /// Frames decoded, by frame number (counting on across loops), oldest first.
        ready: VecDeque<(u64, Arc<Vec<u8>>)>,
        /// The next frame number the decoder makes.
        pos: u64,
        /// The frame the title asks for next: the decoder runs up to `AHEAD` past it.
        want: u64,
        /// Start again from the first frame (a jump back).
        restart: bool,
        stop: bool,
        /// The newest frame handed out.
        last: Option<(u64, Arc<Vec<u8>>)>,
        failed: bool,
    }

    /// What the decoder has for a frame asked for.
    pub enum Got {
        /// The frame, or the newest one before it that was not handed out yet.
        Picture(Arc<Vec<u8>>),
        /// Nothing new so far.
        Later,
        /// Nothing any more: the decoder gave up.
        Failed,
    }

    impl Q {
        fn new() -> Q {
            Q { ready: VecDeque::new(), pos: 0, want: 0, restart: false, stop: false, last: None, failed: false }
        }

        fn take(&mut self, k: u64) -> Got {
            if k < self.last.as_ref().map_or(0, |l| l.0) || k + 1 < self.pos.saturating_sub(self.ready.len() as u64) && !self.ready.iter().any(|f| f.0 == k) {
                // A jump back: from the first frame again.
                self.restart = true;
                self.ready.clear();
                self.last = None;
            }
            self.want = k + 1;
            let mut new = false;
            while self.ready.front().is_some_and(|f| f.0 <= k) {
                self.last = self.ready.pop_front();
                new = true;
            }
            match &self.last {
                // (Frame `k` itself again: asked for once more by a jump to where it is.)
                Some((n, f)) if new || *n == k => Got::Picture(f.clone()),
                _ if self.failed || self.stop => Got::Failed,
                _ => Got::Later,
            }
        }
    }

    /// One playing video's decoder thread; stops when dropped.
    pub struct Stream {
        q: Arc<(Mutex<Q>, Condvar)>,
    }

    /// [frames decoded, ns decoding, times a due frame was not decoded yet, frames handed out]
    pub static STATS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

    impl Stream {
        /// Decodes `avc` from `data` into NV12 frames of `pitch` x `height` (aligned) luma rows.
        pub fn start(name: String, data: Data, avc: Arc<mp4::Avc>, width: u32, pitch: u32, height: u32) -> Stream {
            let q = Arc::new((Mutex::new(Q::new()), Condvar::new()));
            let q2 = q.clone();
            let _ = std::thread::Builder::new().name("avplayer-decode".into()).spawn(move || {
                if let Err(e) = run(&q2, &data, &avc, width, pitch, height) {
                    crate::warn!("avplayer: decoding '{name}' stopped: {e}; black frames from here");
                    q2.0.lock().unwrap().failed = true;
                    q2.1.notify_all();
                }
            });
            Stream { q }
        }

        /// Frame `k`'s pixels, or the newest earlier ones not handed out yet; never waits.
        pub fn frame(&self, k: u64) -> Got {
            use std::sync::atomic::Ordering::Relaxed;
            let (m, cv) = &*self.q;
            let got = m.lock().unwrap().take(k);
            cv.notify_all();
            match got {
                Got::Picture(_) => STATS[3].fetch_add(1, Relaxed),
                Got::Later => STATS[2].fetch_add(1, Relaxed),
                Got::Failed => 0,
            };
            got
        }
    }

    impl Drop for Stream {
        fn drop(&mut self) {
            use std::sync::atomic::Ordering::Relaxed;
            self.q.0.lock().unwrap().stop = true;
            self.q.1.notify_all();
            let [n, ns, late, out] = [0, 1, 2, 3].map(|i| STATS[i].load(Relaxed));
            crate::info!("avplayer: decoding stopped; so far {n} frames decoded, {:.1} ms each, {out} handed out, {late} times asked for one not decoded yet", ns as f64 / 1e6 / n.max(1) as f64);
        }
    }

    pub(super) fn read(data: &Data, file: &mut Option<std::fs::File>, off: u64, buf: &mut [u8]) -> Result<(), String> {
        match data {
            Data::Host(p) => {
                use std::io::{Read, Seek, SeekFrom};
                if file.is_none() {
                    *file = Some(std::fs::File::open(p).map_err(|e| format!("open {}: {e}", p.display()))?);
                }
                let f = file.as_mut().unwrap();
                f.seek(SeekFrom::Start(off)).and_then(|_| f.read_exact(buf)).map_err(|e| format!("read {}: {e}", p.display()))
            }
            Data::Zar(a, node) => match a.read_at(*node, off, buf) {
                Ok(n) if n == buf.len() => Ok(()),
                Ok(n) => Err(format!("read: {n} of {} bytes", buf.len())),
                Err(e) => Err(format!("read: {e}")),
            },
            Data::Bytes(b) => {
                let at = usize::try_from(off).ok().filter(|&o| o.checked_add(buf.len()).is_some_and(|e| e <= b.len())).ok_or("read past the source's end")?;
                buf.copy_from_slice(&b[at..at + buf.len()]);
                Ok(())
            }
        }
    }

    /// The highest level the decoder accepts (5.2). Its sequence parameter sets name levels up to
    /// 6.2 (8K); a 4K movie marked 6.0 (SAROS's opening, High profile) was refused whole ("no
    /// parameter sets"). The level only states buffer and rate limits, which a 4K stream keeps
    /// within 5.2, so a higher one is written as 5.2.
    const MAX_LEVEL: u8 = 52;

    /// Lowers the level of each sequence parameter set in `annex_b` (start-code form) to
    /// `MAX_LEVEL`. level_idc is the set's third byte after its NAL header, fixed in place; the
    /// smaller value cannot form a start code with its neighbours.
    pub(crate) fn cap_level(annex_b: &mut [u8]) {
        let mut i = 0;
        while i + 3 < annex_b.len() {
            if annex_b[i] == 0 && annex_b[i + 1] == 0 && annex_b[i + 2] == 1 {
                let h = i + 3;
                if annex_b[h] & 0x1f == 7 && h + 3 < annex_b.len() && annex_b[h + 3] > MAX_LEVEL {
                    annex_b[h + 3] = MAX_LEVEL;
                }
                i = h;
            } else {
                i += 1;
            }
        }
    }

    /// A sample's NAL units with start codes in place of their size fields.
    fn annex_b(sample: &[u8], nal_len: usize, out: &mut Vec<u8>) {
        out.clear();
        let mut o = 0;
        while o + nal_len <= sample.len() {
            let n = sample[o..o + nal_len].iter().fold(0usize, |a, &b| a << 8 | b as usize);
            o += nal_len;
            let end = (o + n).min(sample.len());
            out.extend_from_slice(&[0, 0, 0, 1]);
            out.extend_from_slice(&sample[o..end]);
            o = end;
        }
    }

    /// A decoder slower than the video: a picture is handed out once, then there is nothing new
    /// until the next one is decoded, however late it is.
    #[test]
    fn a_picture_is_handed_out_once() {
        let mut q = Q::new();
        let add = |q: &mut Q, n: u64| {
            q.ready.push_back((n, Arc::new(vec![n as u8])));
            q.pos = n + 1;
        };
        let got = |q: &mut Q, k: u64| match q.take(k) {
            Got::Picture(f) => f[0] as i32,
            Got::Later => -1,
            Got::Failed => -2,
        };
        assert_eq!(got(&mut q, 0), -1);
        add(&mut q, 0);
        assert_eq!((got(&mut q, 2), got(&mut q, 3), got(&mut q, 4)), (0, -1, -1));
        // Late pictures: the newest one, the ones before it left out.
        add(&mut q, 1);
        add(&mut q, 2);
        assert_eq!((got(&mut q, 6), got(&mut q, 7)), (2, -1));
        // In time: the one asked for; the later one stays for its turn.
        add(&mut q, 7);
        add(&mut q, 8);
        assert_eq!((got(&mut q, 7), got(&mut q, 7), got(&mut q, 8)), (7, 7, 8));
        // A jump back starts the decoder again and hands out nothing meanwhile.
        assert_eq!((got(&mut q, 1), q.restart), (-1, true));
        q.failed = true;
        assert_eq!(got(&mut q, 2), -2);
    }

    fn run(q: &(Mutex<Q>, Condvar), data: &Data, avc: &mp4::Avc, width: u32, pitch: u32, height: u32) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        let (m, cv) = q;
        let new_decoder = || -> Result<Decoder, String> {
            let mut d = Decoder::new(Layout::AvPlayer { width, pitch, rows: height })?;
            let mut headers = avc.headers.clone();
            cap_level(&mut headers);
            d.decode(&headers).map_err(|e| format!("parameter sets: {e}"))?;
            Ok(d)
        };
        let mut dec = new_decoder()?;
        let (mut file, mut sample, mut nal) = (None, Vec::new(), Vec::new());
        let n = avc.samples.len() as u64;
        // `pos`: the next sample (decoding order); `shown`: the next picture's frame number
        // (display order: pictures leave the decoder in the order they are shown).
        let mut pos = 0u64;
        let mut shown = 0u64;
        loop {
            {
                let mut g = m.lock().unwrap();
                loop {
                    if g.stop {
                        return Ok(());
                    }
                    if g.restart {
                        g.restart = false;
                        g.ready.clear();
                        // (Frame numbers count on across loops: back to this loop's first frame.)
                        pos = g.want.saturating_sub(1) / n * n;
                        shown = pos;
                        g.pos = pos;
                        dec = new_decoder()?;
                    }
                    if g.ready.len() < AHEAD && shown < g.want + AHEAD as u64 {
                        break;
                    }
                    g = cv.wait(g).unwrap();
                }
            }
            let (off, len) = avc.samples[(pos % n) as usize];
            sample.resize(len as usize, 0);
            read(data, &mut file, off, &mut sample)?;
            annex_b(&sample, avc.nal_len as usize, &mut nal);
            cap_level(&mut nal);
            let t = Instant::now();
            let mut frames = match dec.decode(&nal) {
                Ok(frames) => frames,
                Err(e) => {
                    static LOGGED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                    if LOGGED.fetch_add(1, Relaxed) < 8 {
                        crate::warn!("avplayer: sample {pos}: {e}");
                    }
                    Vec::new()
                }
            };
            let last = (pos + 1) % n == 0;
            if last {
                // The loop's last sample: the pictures still held for reordering, then a fresh
                // decoder for the next loop.
                if let Ok(rest) = dec.drain() {
                    frames.extend(rest);
                }
            }
            STATS[0].fetch_add(frames.len() as u64, Relaxed);
            STATS[1].fetch_add(t.elapsed().as_nanos() as u64, Relaxed);
            if last {
                dec = new_decoder()?;
            }
            let mut g = m.lock().unwrap();
            if g.restart || g.stop {
                continue;
            }
            for f in frames {
                g.ready.push_back((shown, Arc::new(f.nv12)));
                shown += 1;
            }
            pos += 1;
            if last {
                // (A picture the decoder never gave counts as shown: the next loop starts on time.)
                shown = pos;
            }
            g.pos = shown;
            cv.notify_all();
        }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn an_engine_relative_movie_is_also_looked_for_from_the_game_root() {
        let t = super::source_tries("../../../guest/Content/Movies/Logos.mp4");
        assert_eq!(t.last().unwrap(), "/app0/guest/Content/Movies/Logos.mp4");
        assert_eq!(super::source_tries("/app0/m.mp4"), vec!["/app0/m.mp4".to_string()]);
        assert_eq!(super::source_tries("m.mp4"), vec!["m.mp4".to_string(), "/app0/m.mp4".to_string()]);
        let u = super::source_tries("file://../../../guest/content/movies/openingterminal.mp4");
        assert_eq!(u.last().unwrap(), "/app0/guest/content/movies/openingterminal.mp4");
    }

    #[test]
    fn a_level_above_the_decoders_is_written_as_its_highest() {
        // SPS (profile 100, level 60) then a PPS; the PPS's bytes stay as they are.
        let mut b = vec![0, 0, 0, 1, 0x67, 100, 0, 60, 0xAC, 0, 0, 1, 0x68, 60, 0x3C];
        super::decode::cap_level(&mut b);
        assert_eq!(b, vec![0, 0, 0, 1, 0x67, 100, 0, 52, 0xAC, 0, 0, 1, 0x68, 60, 0x3C]);
        let mut low = vec![0, 0, 1, 0x67, 77, 0, 40];
        super::decode::cap_level(&mut low);
        assert_eq!(low[6], 40);
    }

    use super::mp4::{self, Media};
    use super::{Clock, Schedule};

    fn parse(b: &[u8]) -> Result<Media, String> {
        mp4::parse(&mp4::Bytes(b))
    }
    fn bx(typ: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut v = ((payload.len() + 8) as u32).to_be_bytes().to_vec();
        v.extend_from_slice(typ);
        v.extend_from_slice(payload);
        v
    }
    fn full(typ: &[u8; 4], flags: u32, payload: &[u8]) -> Vec<u8> {
        let mut p = flags.to_be_bytes().to_vec();
        p.extend_from_slice(payload);
        bx(typ, &p)
    }
    fn be(words: &[u32]) -> Vec<u8> {
        words.iter().flat_map(|w| w.to_be_bytes()).collect()
    }
    fn cat(parts: &[Vec<u8>]) -> Vec<u8> {
        parts.concat()
    }

    fn mdhd(timescale: u32, duration: u32) -> Vec<u8> {
        // creation, modification, timescale, duration, language "und", pre-defined
        let mut p = be(&[0, 0, timescale, duration]);
        p.extend_from_slice(&[0x55, 0xC4, 0, 0]);
        full(b"mdhd", 0, &p)
    }
    fn tkhd(id: u32, w: u32, h: u32) -> Vec<u8> {
        let mut p = be(&[0, 0, id, 0, 0, 0, 0, 0, 0]);
        p.extend_from_slice(&[0; 36]);
        p.extend(be(&[w << 16, h << 16]));
        full(b"tkhd", 0, &p)
    }
    fn hdlr(t: &[u8; 4]) -> Vec<u8> {
        let mut p = be(&[0]);
        p.extend_from_slice(t);
        p.extend(be(&[0, 0, 0]));
        p.push(0);
        full(b"hdlr", 0, &p)
    }
    fn video_entry(w: u16, h: u16) -> Vec<u8> {
        let mut p = vec![0; 6];
        p.extend_from_slice(&[0, 1]);
        p.extend_from_slice(&[0; 16]);
        p.extend_from_slice(&w.to_be_bytes());
        p.extend_from_slice(&h.to_be_bytes());
        p.extend_from_slice(&[0; 50]);
        bx(b"avc1", &p)
    }
    fn audio_entry(ch: u16, rate: u32) -> Vec<u8> {
        let mut p = vec![0; 6];
        p.extend_from_slice(&[0, 1]);
        p.extend_from_slice(&[0; 8]);
        p.extend_from_slice(&ch.to_be_bytes());
        p.extend_from_slice(&16u16.to_be_bytes());
        p.extend_from_slice(&[0; 4]);
        p.extend(be(&[rate << 16]));
        bx(b"mp4a", &p)
    }
    fn trak(id: u32, handler: &[u8; 4], entry: Vec<u8>, timescale: u32, duration: u32, stts: &[(u32, u32)]) -> Vec<u8> {
        let mut st = be(&[stts.len() as u32]);
        for &(c, d) in stts {
            st.extend(be(&[c, d]));
        }
        let stsd = full(b"stsd", 0, &cat(&[be(&[1]), entry]));
        let stbl = bx(b"stbl", &cat(&[stsd, full(b"stts", 0, &st)]));
        let mdia = bx(b"mdia", &cat(&[mdhd(timescale, duration), hdlr(handler), bx(b"minf", &stbl)]));
        bx(b"trak", &cat(&[tkhd(id, 0, 0), mdia]))
    }
    fn mvhd(timescale: u32, duration: u32) -> Vec<u8> {
        full(b"mvhd", 0, &cat(&[be(&[0, 0, timescale, duration]), vec![0; 80]]))
    }
    /// A 10 s movie: 1920x1080 at 30 fps (timescale 15360, 512 per frame) and 48 kHz stereo.
    fn moov() -> Vec<u8> {
        bx(b"moov", &cat(&[
            mvhd(1000, 10_000),
            trak(1, b"vide", video_entry(1920, 1080), 15360, 153_600, &[(300, 512)]),
            trak(2, b"soun", audio_entry(2, 48000), 48000, 480_000, &[(468, 1024), (1, 768)]),
        ]))
    }
    fn ftyp() -> Vec<u8> {
        bx(b"ftyp", b"isom\0\0\x02\0isomiso2avc1mp41")
    }
    fn check_movie(m: &Media) {
        let v = m.video.as_ref().unwrap();
        assert_eq!((v.width, v.height, v.frames, v.duration_us), (1920, 1080, 300, 10_000_000));
        assert_eq!(&v.language, b"und\0");
        let a = m.audio.as_ref().unwrap();
        assert_eq!((a.channels, a.sample_rate, a.duration_us), (2, 48000, 10_000_000));
        assert_eq!(m.duration_us, 10_000_000);
    }

    /// Run on PCI 1002:1586 or 1002:7550 with DS_TEST_MP4 pointing at the
    /// local 2955-frame opening. Compare the first 100 NV12 hashes against
    /// a second run with DS_VIDEO_DECODE=software. No media is bundled.
    #[cfg(all(target_os = "linux", target_endian = "little"))]
    #[test]
    #[ignore = "requires the 4K High Profile opening and an affected Radeon render node"]
    fn affected_radeon_opening_hashes() {
        fn hash(bytes: &[u8]) -> u64 {
            bytes.iter().fold(0xcbf29ce484222325, |h, &b| {
                (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
            })
        }

        let path = std::env::var("DS_TEST_MP4").expect("DS_TEST_MP4");
        let m = parse(&std::fs::read(&path).unwrap()).unwrap();
        let v = m.video.unwrap();
        let avc = v.avc.clone().unwrap();
        let (pitch, _, h, _) = super::Player::layout(&v);
        assert_eq!((pitch, h, avc.samples.len()), (3840, 2160, 2955));
        let stream = super::decode::Stream::start(
            path.clone(), super::Data::Host(path.into()), avc, v.width, pitch, h,
        );
        for k in 0..100 {
            let since = std::time::Instant::now();
            let frame = loop {
                match stream.frame(k) {
                    super::decode::Got::Picture(f) => break f,
                    super::decode::Got::Later if since.elapsed().as_secs() < 5 => std::thread::sleep(std::time::Duration::from_millis(1)),
                    _ => panic!("frame {k} was not decoded"),
                }
            };
            assert_eq!(frame.len(), 3840 * 2160 * 3 / 2);
            eprintln!("NV12 {k} {:016x}", hash(&frame));
            if k == 60 {
                // OpenH264 luma. The faulty VA output hashed to e444b28b80a4832f.
                assert_eq!(hash(&frame[..3840 * 2160]), 0x1a70066c723d4ca8);
            }
        }
    }

    /// `DS_TEST_MP4=<file.mp4> [DS_TEST_MP4_SHOT=<out.pgm>] cargo test ... decodes_a_file -- --ignored`:
    /// decodes a real H.264 file through the player's decoder thread, as fast as it goes, and
    /// reports the rate; the shot is frame 60's luma (a PGM picture).
    #[test]
    #[ignore]
    fn decodes_a_file() {
        let path = std::env::var("DS_TEST_MP4").expect("DS_TEST_MP4");
        let bytes = std::fs::read(&path).unwrap();
        let m = parse(&bytes).unwrap();
        let v = m.video.clone().unwrap();
        let avc = v.avc.clone().expect("H.264 in a sample table");
        let (pitch, _, h, _) = super::Player::layout(&v);
        let s = super::decode::Stream::start(path.clone(), super::Data::Host(path.into()), avc.clone(), v.width, pitch, h);
        let t = std::time::Instant::now();
        let n = avc.samples.len() as u64;
        let mut got = 0;
        for k in 0..n {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            let f = loop {
                assert!(std::time::Instant::now() < deadline, "movie frame {k} was not decoded within five seconds");
                match s.frame(k) {
                    super::decode::Got::Picture(f) => break Some(f),
                    super::decode::Got::Failed => break None,
                    super::decode::Got::Later => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            };
            if let Some(f) = f {
                got += 1;
                if k == 60.min(n - 1) {
                    if let Ok(out) = std::env::var("DS_TEST_MP4_SHOT") {
                        let mut pgm = format!("P5 {pitch} {h} 255\n").into_bytes();
                        pgm.extend_from_slice(&f[..(pitch * h) as usize]);
                        std::fs::write(out, pgm).unwrap();
                    }
                }
            }
        }
        let secs = t.elapsed().as_secs_f64();
        eprintln!("{}x{}: {got} of {n} frames in {secs:.2} s: {:.1} fps", v.width, v.height, n as f64 / secs);
        assert_eq!(got, n);
    }

    #[test]
    fn an_aac_tracks_channels_come_from_its_configuration() {
        // (LC at 48 kHz: 5.1, stereo; lengths as one byte and as four.)
        let esds = |config: [u8; 2], long: bool| {
            let len = |n: u8| if long { vec![0x80, 0x80, 0x80, n] } else { vec![n] };
            let info = cat(&[vec![5], len(2), config.to_vec()]);
            let decoder = cat(&[vec![4], len(13 + info.len() as u8), vec![0x40; 13], info]);
            cat(&[vec![3], len(3 + decoder.len() as u8), vec![0, 1, 0], decoder])
        };
        assert_eq!(super::mp4::aac_channels(&esds([0x11, 0xB0], false)), Some(6));
        assert_eq!(super::mp4::aac_channels(&esds([0x11, 0x90], true)), Some(2));
        assert_eq!(super::mp4::aac_channels(&esds([0x11, 0xB0], true)[..12]), None);
        assert_eq!(super::mp4::aac_channels(&[]), None);
    }

    /// A real AAC file made by the system's own encoder: each of six channels has a tone of its
    /// own pitch and a click at one second. Through the player's sound thread the tones come in the
    /// ports' channel order, the click at its sample, also after jumps and in the next play.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_movies_sound_is_decoded_in_time_and_channel_order() {
        use super::decode::Got;
        const RATE: usize = 48000;
        // (Left, right, centre, LFE, left and right surround; the LFE channel carries low tones only.)
        const PITCH: [f64; 6] = [500.0, 800.0, 1100.0, 60.0, 1400.0, 1700.0];
        let dir = std::env::temp_dir().join(format!("dsport-aac-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (wav, mp4) = (dir.join("in.wav"), dir.join("out.mp4"));
        let n = 2 * RATE;
        let mut pcm = Vec::with_capacity(n * 12);
        for i in 0..n {
            for (c, hz) in PITCH.iter().enumerate() {
                let tone = if i < RATE / 2 { (i as f64 * hz * std::f64::consts::TAU / RATE as f64).sin() * 8000.0 } else { 0.0 };
                let click = if c == 0 && (RATE..RATE + 24).contains(&i) { 20000.0 } else { 0.0 };
                pcm.extend_from_slice(&((tone + click) as i16).to_le_bytes());
            }
        }
        // (WAVE_FORMAT_EXTENSIBLE, the 5.1 mask with side surrounds.)
        let mut w = Vec::new();
        w.extend_from_slice(b"RIFF");
        w.extend_from_slice(&(60 + pcm.len() as u32).to_le_bytes());
        w.extend_from_slice(b"WAVEfmt ");
        for (v, bytes) in [(40u32, 4), (0xFFFE, 2), (6, 2), (RATE as u32, 4), (RATE as u32 * 12, 4), (12, 2), (16, 2), (22, 2), (16, 2), (0x60F, 4)] {
            w.extend_from_slice(&v.to_le_bytes()[..bytes]);
        }
        w.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
        w.extend_from_slice(b"data");
        w.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        w.extend_from_slice(&pcm);
        std::fs::write(&wav, w).unwrap();
        let done = std::process::Command::new("/usr/bin/afconvert").args(["-f", "mp4f", "-d", "aac", "-l", "MPEG_5_1_D", "-b", "320000"]).arg(&wav).arg(&mp4).output().unwrap();
        assert!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr));
        let m = parse(&std::fs::read(&mp4).unwrap()).unwrap();
        let blocks = super::Player::schedule(&m, 1).unwrap().per_loop;
        let a = m.audio.unwrap();
        let aac = a.aac.clone().expect("AAC in a sample table");
        assert_eq!((a.channels, a.sample_rate, aac.format.packet_samples), (6, 48000, 1024));
        assert!(aac.skip > 0, "the encoder's delay is in the edit list");
        let s = super::sound::Stream::start("test".into(), super::Data::Host(mp4), aac, blocks);
        let block = |k: u64| -> Vec<i16> {
            let end = std::time::Instant::now() + std::time::Duration::from_secs(20);
            loop {
                assert!(std::time::Instant::now() < end, "block {k} was not decoded");
                match s.block(k) {
                    Got::Picture(b) => return b.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
                    Got::Failed => panic!("the decoder gave up"),
                    Got::Later => std::thread::sleep(std::time::Duration::from_millis(1)),
                }
            }
        };
        let all: Vec<i16> = (0..blocks).flat_map(&block).collect();
        // Each channel's own pitch is the strongest of the six in it.
        for c in 0..6 {
            let power = |hz: f64| {
                let (mut re, mut im) = (0.0, 0.0);
                for i in 4800..19200 {
                    let (sin, cos) = (i as f64 * hz * std::f64::consts::TAU / RATE as f64).sin_cos();
                    re += all[i * 6 + c] as f64 * cos;
                    im += all[i * 6 + c] as f64 * sin;
                }
                (re * re + im * im).sqrt() / 14400.0 * 2.0
            };
            let got = PITCH.map(power);
            assert!(got[c] > 5000.0 && (0..6).all(|o| o == c || got[o] < got[c] / 10.0), "channel {c}: {got:.0?}");
        }
        let loudest = |samples: &[i16], from: usize| from + (0..samples.len() / 6).max_by_key(|i| samples[i * 6].unsigned_abs()).unwrap();
        let (k, late) = ((RATE / 1024) as u64, RATE / 1024 * 1024);
        let near = |at: usize| (RATE..RATE + 24).contains(&at);
        let at = loudest(&all[RATE * 3 * 6 / 4..], RATE * 3 / 4);
        assert!(near(at), "the click at {at}");
        // A jump back, a jump on, and the next play of a loop.
        for first in [k - 20, k, blocks + k] {
            let again = block(first);
            let at = if first == k - 20 {
                let rest: Vec<i16> = again.into_iter().chain((first + 1..=k).flat_map(&block)).collect();
                loudest(&rest, late - 20 * 1024)
            } else {
                loudest(&again, late)
            };
            assert!(near(at), "from block {first} the click at {at}");
        }
        drop(s);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn mp4_header_first() {
        let f = cat(&[ftyp(), moov(), bx(b"mdat", &[0xAB; 4000])]);
        check_movie(&parse(&f[..]).unwrap());
    }

    #[test]
    fn mp4_moov_at_end() {
        let f = cat(&[ftyp(), bx(b"free", &[0; 10]), bx(b"mdat", &[0xAB; 4000]), moov()]);
        check_movie(&parse(&f[..]).unwrap());
    }

    #[test]
    fn mp4_cut_short_mdat_keeps_a_leading_moov() {
        let f = cat(&[ftyp(), moov(), bx(b"mdat", &[0xAB; 4000])]);
        check_movie(&parse(&f[..f.len() - 1000]).unwrap());
    }

    #[test]
    fn mp4_truncated_never_panics() {
        // Every prefix of both layouts parses or fails cleanly; moov cut short fails.
        for f in [cat(&[ftyp(), moov(), bx(b"mdat", &[1; 64])]), cat(&[ftyp(), bx(b"mdat", &[1; 64]), moov()])] {
            for n in 0..f.len() {
                let _ = parse(&f[..n]);
            }
        }
        let f = cat(&[ftyp(), bx(b"mdat", &[1; 64]), moov()]);
        assert!(parse(&f[..f.len() - 10]).is_err());
        // Garbage sizes inside moov fail too.
        let mut bad = cat(&[ftyp(), moov()]);
        let at = ftyp().len() + 8 + mvhd(1, 1).len();
        bad[at..at + 4].copy_from_slice(&0xFFFF_FFF0u32.to_be_bytes());
        assert!(parse(&bad[..]).is_err());
        assert!(parse(b"not an mp4 at all").is_err());
        assert!(parse(&[]).is_err());
    }

    #[test]
    fn mp4_fragmented() {
        // moov with empty sample tables and no duration; two fragments of 60 frames at 1/30 s
        // (one with per-sample durations, one with the tfhd default) and one with trex's default.
        let moov = bx(b"moov", &cat(&[
            mvhd(1000, 0),
            trak(1, b"vide", video_entry(1280, 720), 30000, 0, &[]),
            bx(b"mvex", &cat(&[full(b"trex", 0, &be(&[1, 1, 1000, 0, 0]))])),
        ]));
        let traf = |flags: u32, extra: Vec<u8>, trun_flags: u32, count: u32, per: Vec<u8>| {
            let tfhd = full(b"tfhd", flags, &cat(&[be(&[1]), extra]));
            let trun = full(b"trun", trun_flags, &cat(&[be(&[count]), per]));
            bx(b"moof", &cat(&[full(b"mfhd", 0, &be(&[1])), bx(b"traf", &cat(&[tfhd, trun]))]))
        };
        let per_sample = be(&vec![1000; 60]);
        let f = cat(&[
            ftyp(),
            moov,
            traf(0, vec![], 0x100, 60, per_sample),
            bx(b"mdat", &[0; 32]),
            traf(8, be(&[1000]), 0, 60, vec![]),
            bx(b"mdat", &[0; 32]),
            traf(0, vec![], 0, 60, vec![]),
            bx(b"mdat", &[0; 32]),
        ]);
        let m = parse(&f[..]).unwrap();
        let v = m.video.unwrap();
        assert_eq!((v.width, v.height, v.frames, v.duration_us), (1280, 720, 180, 6_000_000));
        assert!(m.audio.is_none());
    }

    #[test]
    fn mp4_fallback_is_five_seconds_at_30_fps() {
        let m = mp4::fallback();
        let v = m.video.unwrap();
        assert_eq!((v.frames, v.duration_us, m.duration_us), (150, 5_000_000, 5_000_000));
    }

    #[test]
    fn clock_pauses_and_seeks() {
        let mut c = Clock::start(1_000);
        assert_eq!(c.elapsed(1_500), 500);
        c.pause(2_000);
        assert_eq!(c.elapsed(9_000), 1_000);
        c.resume(10_000);
        assert_eq!(c.elapsed(10_250), 1_250);
        c.seek(5_000, 11_000);
        assert_eq!(c.elapsed(11_100), 5_100);
        c.pause(12_000);
        c.seek(0, 13_000);
        assert_eq!(c.elapsed(20_000), 0);
    }

    /// 30 fps for 1 s.
    const S: Schedule = Schedule { per_loop: 30, span_us: 1_000_000, period_us: 1_000_000 };

    #[test]
    fn frames_follow_the_clock() {
        let mut next = 0;
        assert_eq!(S.take(0, &mut next, 0, false), Some(0));
        assert_eq!(S.take(10_000, &mut next, 0, false), None);
        assert_eq!(S.take(33_334, &mut next, 0, false), Some(1));
        // A late caller gets the latest frame, skipping the ones it missed.
        assert_eq!(S.take(500_000, &mut next, 0, false), Some(15));
        assert_eq!(S.stamp(15), 500_000);
        // The last frame holds; at the end of a non-looping play nothing more comes.
        assert_eq!(S.take(999_999, &mut next, 0, false), Some(29));
        assert_eq!(S.take(1_000_000, &mut next, 0, false), None);
        assert_eq!(S.take(5_000_000, &mut next, 0, false), None);
    }

    #[test]
    fn looping_restarts_the_stamps() {
        let mut next = 0;
        assert_eq!(S.take(990_000, &mut next, 0, true), Some(29));
        let k = S.take(1_000_000, &mut next, 0, true).unwrap();
        assert_eq!((k, S.stamp(k), S.due(k)), (30, 0, 1_000_000));
        let k = S.take(2_500_000, &mut next, 0, true).unwrap();
        assert_eq!((S.stamp(k), S.due(k)), (500_000, 2_500_000));
    }

    #[test]
    fn title_synced_frames_come_in_order_up_to_the_lead() {
        // Two buffers' worth ahead (66.7 ms): frames 0..=2 at once, then one per frame time.
        let ahead = S.due(2);
        let mut next = 0;
        let got: Vec<_> = std::iter::from_fn(|| S.take(0, &mut next, ahead, false)).collect();
        assert_eq!(got, [0, 1, 2]);
        assert_eq!(S.take(33_334, &mut next, ahead, false), Some(3));
        assert_eq!(S.take(33_334, &mut next, ahead, false), None);
        // Never skips, even when called late.
        assert_eq!(S.take(900_000, &mut next, ahead, false), Some(4));
        let mut next = 29;
        assert_eq!(S.take(2_000_000, &mut next, ahead, false), Some(29));
        assert_eq!(S.take(2_000_000, &mut next, ahead, false), None);
    }

    #[test]
    fn audio_schedule_is_gapless() {
        // 48 kHz, 1024-sample frames: 21.333 ms apart.
        let s = Schedule { per_loop: 469, span_us: 469 * 1024 * 1_000_000 / 48_000, period_us: 10_000_000 };
        assert_eq!(s.due(1), 21_333);
        assert!(s.due(3).abs_diff(64_000) <= 1);
        assert_eq!(s.due(469), 10_000_000);
    }
}

#[cfg(test)]
mod position_tests {
    #[test]
    fn the_position_stops_at_the_end_or_starts_again() {
        let p = super::position_ms;
        assert_eq!((p(1_500_000, 4_000_000, false), p(9_000_000, 4_000_000, false)), (1500, 4000));
        assert_eq!((p(9_000_000, 4_000_000, true), p(9, 0, true)), (1000, 0));
    }
}
