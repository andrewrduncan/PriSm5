//! NGS2's mixer (#57, stage 1): sampler voices read their waveform blocks, sources send through
//! their ports (volume × matrix) into the voices they are patched to, submixers sum, a mastering
//! voice converts its channels into its render buffer. Generic for every title; the layouts are
//! the library's (see ngs2.rs). Reverb is dry for now: a reverb voice gives no output.
//!
//! The engine is plain data: voices by handle, rendered one grain at a time, each voice pulling
//! from the voices patched into it (a source is rendered before the voice that reads it). Samples
//! are planar f32, channel `c` at `[c * grain ..][.. grain]`.

use super::ajm::OpusStream;
use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

/// Waveform type 0x43: Opus, as a chain of {u16 little-endian length, packet} (seen in a title's
/// music: TOC 0xfc, 20 ms CELT frames; the block's skip is the stream's pre-skip, 312).
pub const OPUS_PACKETS: u32 = 0x43;

/// What a voice's rack makes of it.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Kind {
    Sampler,
    Submixer,
    Reverb,
    Mastering,
    /// A custom or unknown rack: no output.
    Other,
}

impl Kind {
    pub fn of_rack(id: u32) -> Kind {
        match id {
            0x1000 => Kind::Sampler,
            0x2000 => Kind::Submixer,
            0x2001 => Kind::Reverb,
            0x3000 => Kind::Mastering,
            _ => Kind::Other,
        }
    }
}

/// The play state; a voice's state flags are its value (a PLAY reads as 1 until the next render).
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Play {
    Empty = 0,
    Playing = 3,
    Paused = 5,
    Stopped = 0xb,
}

/// The most ports and matrices a voice has here.
pub const PORTS: usize = 8;
pub const MATRICES: usize = 16;

#[derive(Clone, Copy, Debug)]
pub struct Port {
    pub dest: Option<u64>,
    pub input: u32,
    pub volume: f32,
    pub matrix: i32,
    /// The volume heard at the end of the last grain mixed through it (NaN: none yet): a change
    /// goes from it to `volume` across the next grain (`Mixer::ramp`).
    pub heard: f32,
}

impl Default for Port {
    fn default() -> Port {
        Port { dest: None, input: 0, volume: 1.0, matrix: -1, heard: f32::NAN }
    }
}

/// A waveform's format: {type, channels, sample rate, codec config, frame margin, frame offset}.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Format {
    pub ty: u32,
    pub channels: u32,
    pub rate: u32,
    pub config: u32,
}

/// One waveform block, its data at `base + offset` of the address the title added it with.
#[derive(Clone, Copy, Debug)]
pub struct Block {
    pub at: usize,
    pub size: usize,
    pub repeats: u32,
    pub skip: u32,
    pub samples: u32,
    pub user: u64,
}

/// Bytes per sample of the PCM waveform types 0x10..0x1b (8, 16, 24, 32-bit integer, 32/64-bit
/// float, each little and big endian); 0 for other types.
pub fn pcm_bytes(ty: u32) -> usize {
    const BYTES: [usize; 12] = [1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 8, 8];
    ty.checked_sub(0x10).and_then(|k| BYTES.get(k as usize)).copied().unwrap_or(0)
}

/// One PCM sample of type `ty` at `p` as f32 in [-1, 1).
///
/// # Safety
/// `p` must be readable for `pcm_bytes(ty)` bytes.
unsafe fn pcm_sample(ty: u32, p: *const u8) -> f32 {
    let n = pcm_bytes(ty);
    let mut b = [0u8; 8];
    // SAFETY: the caller's.
    unsafe { std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), n) };
    if ty & 1 == 1 {
        b[..n].reverse();
    }
    match ty & !1 {
        // (One byte has no order: 0x11 is the unsigned kind, as WAVE files have it.)
        0x10 if ty == 0x11 => (b[0] as f32 - 128.0) / 128.0,
        0x10 => (b[0] as i8) as f32 / 128.0,
        0x12 => i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0,
        0x14 => (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0,
        0x16 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0,
        0x18 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        0x1a => f64::from_le_bytes(b) as f32,
        _ => 0.0,
    }
}

/// Whether `len` bytes at an address can be read now. Sample data is read at render time, long
/// after the call that named it: the title may have unmapped it since.
pub type Readable = fn(usize, usize) -> bool;

/// Reads that found their block's data unmapped (silence instead, time goes on).
pub static UNREADABLE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Counts a read whose data is not mapped; the first 8 logged with the voice and where.
fn unmapped(voice: u64, at: usize, size: usize, offset: usize) {
    let n = UNREADABLE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if n < 8 {
        crate::warn!("ngs2: voice {voice:#x}: a block's data at {at:#x} (size {size:#x}, read at +{offset:#x}) is not mapped at render time: silence ({} of the first 8)", n + 1);
    }
}

/// A level, volume or ratio from the title: not finite reads as 0, so one NaN cannot silence
/// or burst a whole submix.
pub fn finite(x: f32) -> f32 {
    if x.is_finite() { x } else { 0.0 }
}

pub struct Voice {
    pub kind: Kind,
    pub play: Play,
    /// A PLAY since the last render: the flags read 1.
    pub play_pending: bool,
    /// Submixer and mastering: their channels (setup); a sampler: its waveform's.
    pub channels: u32,
    pub format: Format,
    pub blocks: VecDeque<Block>,
    /// Frames of the front block already read, and its plays left after this one.
    pub block_frame: u32,
    pub block_plays_done: u32,
    /// Opus: the byte of the front block's next packet, the frames of its pre-skip dropped, the
    /// stream's decoder (one stream across joined blocks) and a scratch buffer.
    pub block_byte: usize,
    pub block_skipped: u32,
    pub opus: Option<OpusStream>,
    scratch: Vec<f32>,
    /// Opus: the bytes of a packet begun in an earlier block (a stream's blocks are slices of
    /// one byte stream: a packet runs on into the next block).
    carry: Vec<u8>,
    /// VAG: each channel's last samples, and the address after the last unit read (a block that
    /// starts elsewhere starts from silence).
    vag: Vec<super::ngs2_vag::History>,
    vag_next: usize,
    /// The voice's handle (logs).
    pub handle: u64,
    /// Pitch ratio (1.0 = the waveform's rate).
    pub ratio: f32,
    /// Fractional read position into `fifo` (frames).
    pub phase: f64,
    /// Decoded frames not yet read, interleaved.
    pub fifo: Vec<f32>,
    pub ports: [Port; PORTS],
    pub matrices: Vec<Vec<f32>>,
    pub output_id: u32,
    pub decoded_samples: u64,
    pub decoded_bytes: u64,
    pub current_user: u64,
    pub waveform_data: u64,
    /// This grain's output, planar; empty when silent.
    pub out: Vec<f32>,
    pub rendered: bool,
    /// A submixer's UserFx (param 0x20000004): the title's handler for the bus.
    pub user_fx: Option<UserFx>,
}

/// A submixer's UserFx as the title set it (param 0x20000004, 40 bytes: header, handler, three
/// user data words), and whether its next call is the first since.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserFx {
    pub handler: u64,
    pub data: [u64; 3],
    pub first: bool,
    /// Which setting this is (`USER_FX_SERIAL`): a call's result is taken back only while it stays.
    pub serial: u64,
}

/// The UserFx settings made, numbering them.
pub static USER_FX_SERIAL: AtomicU64 = AtomicU64::new(1);

/// What the handler is called with (48 bytes): the bus's channels as one pointer each to a
/// grain of f32 samples, which it may change in place; the user data; flags (1 on its first
/// call after being set, then 0: as the AnyPS5 reference assumes, not measured on a console);
/// channels, grain samples and the output rate.
#[repr(C)]
#[derive(Debug)]
pub struct UserFxContext {
    pub channel_data: *mut *mut f32,
    pub data: [u64; 3],
    pub flags: u32,
    pub num_channels: u32,
    pub num_grain_samples: u32,
    pub sample_rate: u32,
}

/// Calls a UserFx handler with its context; the handler's result.
pub type UserFxCall = unsafe fn(handler: u64, ctx: *mut UserFxContext) -> i32;

/// UserFx calls: [calls, total ns, the longest ns, calls that returned nonzero].
pub static USER_FX_STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

impl Voice {
    pub fn new(kind: Kind) -> Voice {
        Voice {
            kind,
            play: Play::Empty,
            play_pending: false,
            channels: match kind {
                Kind::Submixer | Kind::Reverb => 2,
                Kind::Mastering => 2,
                _ => 0,
            },
            format: Format::default(),
            blocks: VecDeque::new(),
            block_frame: 0,
            block_plays_done: 0,
            block_byte: 0,
            block_skipped: 0,
            opus: None,
            scratch: Vec::new(),
            carry: Vec::new(),
            vag: Vec::new(),
            vag_next: 0,
            handle: 0,
            ratio: 1.0,
            phase: 0.0,
            fifo: Vec::new(),
            ports: [Port::default(); PORTS],
            matrices: vec![Vec::new(); MATRICES],
            output_id: 0,
            decoded_samples: 0,
            decoded_bytes: 0,
            current_user: 0,
            waveform_data: 0,
            out: Vec::new(),
            rendered: false,
            user_fx: None,
        }
    }

    /// The state flags the title reads.
    pub fn state_flags(&self) -> u32 {
        if self.play_pending { 1 } else { self.play as u32 }
    }

    /// Every port's volume heard forgotten (a new sound: its first grain is at the volume set).
    pub fn forget_heard(&mut self) {
        for p in self.ports.iter_mut() {
            p.heard = f32::NAN;
        }
    }

    /// Events: 1 play, 2 stop, 4 and 8 kill, 16 pause, 32 resume. False for another id.
    pub fn event(&mut self, id: u32) -> bool {
        match id {
            // PLAY (as Kyty's NGS2): only an Empty or Stopped voice starts playing, a Paused one
            // stays paused; every PLAY reads as 1 until the next render and restarts the
            // resampler (its read-ahead here) but not the block position.
            1 => {
                if matches!(self.play, Play::Empty | Play::Stopped) {
                    self.play = Play::Playing;
                    // A new sound: its ports' volumes are not ramped in from the last one's.
                    self.forget_heard();
                }
                self.play_pending = true;
                self.phase = 0.0;
                self.fifo.clear();
            }
            2 => {
                if matches!(self.play, Play::Playing | Play::Paused) {
                    self.play = Play::Stopped;
                }
            }
            4 | 8 => self.play = Play::Empty,
            16 => {
                if self.play == Play::Playing {
                    self.play = Play::Paused;
                }
            }
            32 => {
                if self.play == Play::Paused {
                    self.play = Play::Playing;
                }
            }
            _ => return false,
        }
        true
    }

    /// A sampler's setup: its format; the blocks and the position start over.
    pub fn setup(&mut self, f: Format) {
        self.forget_heard();
        // The title's numbers unchecked would make the read-ahead giant: 1 Hz..768 kHz, 1..8 channels.
        let f = Format { rate: f.rate.clamp(1, 768_000), channels: f.channels.clamp(1, 8), ..f };
        self.format = f;
        self.channels = f.channels;
        self.blocks.clear();
        self.block_frame = 0;
        self.block_plays_done = 0;
        self.fifo.clear();
        self.phase = 0.0;
        self.decoded_samples = 0;
        self.decoded_bytes = 0;
        self.block_byte = 0;
        self.block_skipped = 0;
        self.opus = None;
        self.carry.clear();
        self.vag.clear();
        self.vag_next = 0;
    }

    /// Adds blocks (flags: 4 clear the list first, 8 keep only the front block).
    pub fn add_blocks(&mut self, data: usize, flags: u32, list: &[Block]) {
        if flags & 4 != 0 {
            self.blocks.clear();
            self.block_frame = 0;
            self.block_plays_done = 0;
            self.block_byte = 0;
            self.block_skipped = 0;
            self.carry.clear();
            if let Some(o) = &mut self.opus {
                o.reset();
            }
        } else if flags & 8 != 0 {
            self.blocks.truncate(1);
        }
        self.waveform_data = data as u64;
        self.blocks.extend(list.iter().map(|b| Block { at: data + b.at, ..*b }));
    }

    /// The front block leaves: the next one starts at its first frame and first play.
    fn pop_block(&mut self) {
        self.blocks.pop_front();
        self.block_frame = 0;
        self.block_plays_done = 0;
        self.block_byte = 0;
        self.block_skipped = 0;
    }

    /// Bytes of one frame of PCM, 0 when the type is not PCM.
    fn frame_bytes(&self) -> usize {
        pcm_bytes(self.format.ty) * self.format.channels as usize
    }

    /// Decodes up to `frames` more frames into the fifo from the blocks, in order; a block
    /// ends after its plays (1 + repeats; u32::MAX repeats = for ever). A type that is not
    /// decoded here still takes its frames, silent, so the title's blocks finish in time.
    ///
    /// # Safety
    /// Every block's data must be readable as far as its size says.
    unsafe fn fill(&mut self, frames: usize, readable: Readable) {
        if self.format.ty == OPUS_PACKETS && matches!(self.format.channels, 1 | 2) {
            if self.opus.as_ref().is_none_or(|o| o.channels() != self.format.channels as usize) {
                self.opus = OpusStream::new(self.format.channels);
            }
            if self.opus.is_some() {
                // SAFETY: the caller's.
                unsafe { self.fill_opus(frames, readable) };
                return;
            }
        }
        if self.format.ty == super::ngs2_vag::TYPE {
            // SAFETY: the caller's.
            unsafe { self.fill_vag(frames, readable) };
            return;
        }
        let ch = self.format.channels.max(1) as usize;
        let fb = self.frame_bytes();
        let mut want = frames;
        while want > 0 {
            let Some(b) = self.blocks.front().copied() else { break };
            let total = if b.samples != 0 {
                b.samples
            } else if fb != 0 {
                (b.size / fb) as u32
            } else {
                0
            };
            let start = b.skip;
            let left = total.saturating_sub(self.block_frame) as usize;
            if left == 0 {
                // The block's play is over: again, or the next block.
                // (A block of no frames has nothing to play again: it leaves at once.)
                if total != 0 && (b.repeats == u32::MAX || self.block_plays_done < b.repeats) {
                    self.block_plays_done += 1;
                    self.block_frame = 0;
                    continue;
                }
                self.pop_block();
                continue;
            }
            self.current_user = b.user;
            let n = left.min(want);
            // The frames this read takes, checked as mapped once per block and grain.
            let first = (start + self.block_frame) as usize;
            let ok = fb == 0 || {
                let (lo, hi) = (first * fb, ((first + n) * fb).min(b.size));
                hi <= lo || readable(b.at + lo, hi - lo)
            };
            if !ok {
                unmapped(self.handle, b.at, b.size, first * fb);
            }
            let fb = if ok { fb } else { 0 };
            for k in 0..n {
                let frame = (start + self.block_frame) as usize + k;
                for c in 0..ch {
                    let s = if fb != 0 && (frame + 1) * fb <= b.size {
                        // SAFETY: within the block, as the caller promises.
                        unsafe { pcm_sample(self.format.ty, (::platform::guestspace::host(b.at as u64) as *const u8).add(frame * fb + c * pcm_bytes(self.format.ty))) }
                    } else {
                        0.0
                    };
                    self.fifo.push(s);
                }
            }
            self.block_frame += n as u32;
            self.decoded_samples += n as u64;
            self.decoded_bytes += (n * fb) as u64;
            want -= n;
        }
    }

    /// `fill` for Opus packets: decodes packets until `frames` more frames are in the fifo. A
    /// stream's blocks are slices of one byte stream of {u16 length, packet}: a packet begun at a
    /// block's end goes on in the next block (its bytes wait in `carry`), and a block leaves once
    /// its bytes are taken. The block where a packet ends gives its frames: its skip drops the
    /// first ones (the pre-skip), its samples (when not 0) end it. Data not mapped ends the block
    /// (counted, the first 8 logged); a damaged packet gives nothing and the next one follows.
    ///
    /// # Safety
    /// As `fill`.
    unsafe fn fill_opus(&mut self, frames: usize, readable: Readable) {
        let ch = self.format.channels as usize;
        let mut pcm = std::mem::take(&mut self.scratch);
        let mut got = 0;
        while got < frames {
            let Some(b) = self.blocks.front().copied() else { break };
            let over = (b.samples != 0 && self.block_frame >= b.samples) || self.block_byte >= b.size;
            if over {
                // Again only after a pass that gave frames: an endless block whose packets give
                // none (damaged, or all pre-skip) would loop here for ever.
                if self.block_frame > 0 && (b.repeats == u32::MAX || self.block_plays_done < b.repeats) {
                    self.block_plays_done += 1;
                    (self.block_frame, self.block_byte, self.block_skipped) = (0, 0, 0);
                    self.carry.clear();
                    if let Some(o) = &mut self.opus {
                        o.reset();
                    }
                    continue;
                }
                self.pop_block();
                continue;
            }
            // Take the bytes the packet still needs from this block: first its length, then it.
            let need = if self.carry.len() < 2 { 2 } else { 2 + u16::from_le_bytes([self.carry[0], self.carry[1]]) as usize };
            let take = (need - self.carry.len()).min(b.size - self.block_byte);
            let p = b.at + self.block_byte;
            if take > 0 {
                if !readable(p, take) {
                    unmapped(self.handle, b.at, b.size, self.block_byte);
                    self.carry.clear();
                    self.pop_block();
                    continue;
                }
                // SAFETY: mapped (checked above), within the block.
                self.carry.extend_from_slice(unsafe { std::slice::from_raw_parts(::platform::guestspace::host(p as u64) as *const u8, take) });
                self.block_byte += take;
                self.decoded_bytes += take as u64;
            }
            if self.carry.len() < 2 || self.carry.len() < 2 + u16::from_le_bytes([self.carry[0], self.carry[1]]) as usize {
                // The rest of the length or the packet is in the next block (this one is used up).
                continue;
            }
            pcm.clear();
            let n = self.opus.as_mut().and_then(|o| o.decode(&self.carry[2..], &mut pcm)).unwrap_or(0);
            self.carry.clear();
            let drop = (b.skip - self.block_skipped.min(b.skip)).min(n as u32) as usize;
            self.block_skipped += drop as u32;
            let mut take = n - drop;
            if b.samples != 0 {
                take = take.min((b.samples - self.block_frame) as usize);
            }
            self.fifo.extend_from_slice(&pcm[drop * ch..(drop + take) * ch]);
            self.block_frame += take as u32;
            self.decoded_samples += take as u64;
            self.current_user = b.user;
            got += take;
        }
        self.scratch = pcm;
    }

    /// `fill` for VAG units (ngs2_vag.rs), a turn of one unit a channel at a time. A block's skip
    /// drops its first frames, its samples (when not 0) end it. A repeat goes on from the samples
    /// at the block's end, as the older console's sound chip does. Data not mapped ends the block.
    ///
    /// # Safety
    /// As `fill`.
    unsafe fn fill_vag(&mut self, frames: usize, readable: Readable) {
        use super::ngs2_vag::{decode, UNIT, UNIT_SAMPLES};
        let ch = self.format.channels.max(1) as usize;
        let turn = UNIT * ch;
        self.vag.resize(ch, [0; 4]);
        let mut got = 0;
        while got < frames {
            let Some(b) = self.blocks.front().copied() else { break };
            if (b.samples != 0 && self.block_frame >= b.samples) || self.block_byte + turn > b.size {
                // (Again only after a pass that gave frames, as for Opus.)
                if self.block_frame > 0 && (b.repeats == u32::MAX || self.block_plays_done < b.repeats) {
                    self.block_plays_done += 1;
                    (self.block_frame, self.block_byte, self.block_skipped) = (0, 0, 0);
                    self.vag_next = b.at;
                    continue;
                }
                self.pop_block();
                continue;
            }
            let p = b.at + self.block_byte;
            if !readable(p, turn) {
                unmapped(self.handle, b.at, b.size, self.block_byte);
                self.pop_block();
                continue;
            }
            if p != self.vag_next {
                self.vag.fill([0; 4]);
            }
            let mut pcm = [[0i16; UNIT_SAMPLES]; 8];
            for (c, h) in self.vag.iter_mut().enumerate() {
                // SAFETY: mapped (checked above), within the block.
                let u: [u8; UNIT] = unsafe { (::platform::guestspace::host((p + c * UNIT) as u64) as *const [u8; UNIT]).read_unaligned() };
                pcm[c] = decode(&u, h);
            }
            self.block_byte += turn;
            self.vag_next = p + turn;
            self.decoded_bytes += turn as u64;
            let drop = (b.skip - self.block_skipped.min(b.skip)).min(UNIT_SAMPLES as u32) as usize;
            self.block_skipped += drop as u32;
            let mut take = UNIT_SAMPLES - drop;
            if b.samples != 0 {
                take = take.min((b.samples - self.block_frame) as usize);
            }
            for k in drop..drop + take {
                self.fifo.extend(pcm[..ch].iter().map(|s| s[k] as f32 / 32768.0));
            }
            self.block_frame += take as u32;
            self.decoded_samples += take as u64;
            self.current_user = b.user;
            got += take;
        }
    }

    /// A sampler's grain: `grain` frames at the output rate from its waveform at its rate and
    /// pitch. At the output rate and pitch 1 the frames are copied as they are; otherwise a
    /// 32-tap Kaiser-windowed sinc (cut off at 0.46 of the source rate, 256 phases interpolated)
    /// makes them: linear interpolation left images of a pitched source up to 20 kHz (ng209's
    /// spectrum). (Above the output rate, pitch up, the kernel is not narrowed: what lies above
    /// the output's Nyquist can alias.) The fifo holds `HIST` frames of history before the read
    /// position. The voice stops when its blocks run out.
    ///
    /// # Safety
    /// As `fill`.
    unsafe fn render_sampler(&mut self, grain: usize, out_rate: u32, readable: Readable) {
        let ch = self.format.channels.max(1) as usize;
        if self.fifo.is_empty() {
            self.fifo.resize(HIST * ch, 0.0);
        }
        let step = finite(self.ratio) as f64 * self.format.rate.max(1) as f64 / out_rate.max(1) as f64;
        let exact = step == 1.0 && self.phase == 0.0;
        let end = self.phase + step * grain as f64;
        let need = HIST + end.floor() as usize + if exact { 0 } else { TAPS - HIST };
        let have = self.fifo.len() / ch;
        if need > have {
            // SAFETY: the caller's.
            unsafe { self.fill(need - have, readable) };
        }
        let have = self.fifo.len() / ch;
        self.out.clear();
        self.out.resize(ch * grain, 0.0);
        if exact {
            for i in 0..grain.min(have.saturating_sub(HIST)) {
                for c in 0..ch {
                    self.out[c * grain + i] = self.fifo[(HIST + i) * ch + c];
                }
            }
        } else {
            let table = kernel();
            let mut h = [0f32; TAPS];
            for i in 0..grain {
                let p = self.phase + step * i as f64;
                let k = p.floor() as usize;
                let f = (p - k as f64) * PHASES as f64;
                let ph = (f as usize).min(PHASES - 1);
                let w = (f - ph as f64) as f32;
                let (r0, r1) = (&table[ph], &table[ph + 1]);
                for t in 0..TAPS {
                    h[t] = r0[t] + (r1[t] - r0[t]) * w;
                }
                for c in 0..ch {
                    let mut acc = 0f32;
                    for t in 0..TAPS.min(have.saturating_sub(k)) {
                        acc += self.fifo[(k + t) * ch + c] * h[t];
                    }
                    self.out[c * grain + i] = acc;
                }
            }
        }
        let used = (end.floor() as usize).min(have.saturating_sub(HIST));
        self.phase = end - used as f64;
        if self.phase < 0.0 || !self.phase.is_finite() {
            self.phase = 0.0;
        }
        self.fifo.drain(..used * ch);
        if self.blocks.is_empty() && self.fifo.len() / ch <= HIST + 1 {
            self.play = Play::Stopped;
        }
    }
}

/// The resampler's taps, phases between two frames, and the frames of history kept before the
/// read position (the taps reach `HIST` frames back and `TAPS - HIST` ahead).
const TAPS: usize = 32;
const PHASES: usize = 256;
const HIST: usize = TAPS / 2 - 1;

/// The resampler's kernel: per phase (0..=PHASES, fraction of a frame) its TAPS weights, a sinc cut
/// off at 0.46 of the source rate under a Kaiser window (β 9), each phase summing to 1.
pub fn kernel() -> &'static [[f32; TAPS]] {
    static K: std::sync::OnceLock<Vec<[f32; TAPS]>> = std::sync::OnceLock::new();
    K.get_or_init(|| {
        let i0 = |x: f64| {
            let (mut sum, mut term) = (1.0f64, 1.0f64);
            for k in 1..40 {
                term *= (x / 2.0) * (x / 2.0) / (k as f64 * k as f64);
                sum += term;
            }
            sum
        };
        let (fc, beta) = (0.46f64, 9.0f64);
        (0..=PHASES)
            .map(|ph| {
                let frac = ph as f64 / PHASES as f64;
                let mut row = [0f64; TAPS];
                for (t, r) in row.iter_mut().enumerate() {
                    let x = t as f64 - HIST as f64 - frac;
                    let sinc = if x == 0.0 { 1.0 } else { (std::f64::consts::PI * 2.0 * fc * x).sin() / (std::f64::consts::PI * 2.0 * fc * x) };
                    let u = x / (TAPS / 2) as f64;
                    let win = if u.abs() >= 1.0 { 0.0 } else { i0(beta * (1.0 - u * u).sqrt()) / i0(beta) };
                    *r = sinc * win;
                }
                let sum: f64 = row.iter().sum();
                let mut out = [0f32; TAPS];
                for t in 0..TAPS {
                    out[t] = (row[t] / sum) as f32;
                }
                out
            })
            .collect()
    })
}

/// Kyty's and the library's default level from source channel `src` of `sc` to `dst` of `dc`
/// when a port has no matrix: mono and stereo meet at √½, mono into more than two channels goes
/// to the centre (channel 2), otherwise channel to the same channel.
pub fn default_level(sc: u32, src: u32, dc: u32, dst: u32) -> f32 {
    if (sc == 1 && dc == 2) || (sc == 2 && dc == 1) {
        return std::f32::consts::FRAC_1_SQRT_2;
    }
    if sc == 1 && dc > 2 {
        return if dst == 2 { 1.0 } else { 0.0 };
    }
    if src == dst { 1.0 } else { 0.0 }
}

/// A system's voices by handle, and its output rate.
pub struct Mixer {
    pub voices: BTreeMap<u64, Voice>,
    pub rate: u32,
    pub readable: Readable,
    /// At the last render: playing samplers read faster than the output rate (pitched up, the
    /// resampler's kernel not narrowed), and the largest step among them.
    pub pitched_up: u32,
    pub largest_step: f32,
    /// How UserFx handlers are called (None: they are not: `tune ngs2_user_fx` 0, or a test).
    pub user_fx: Option<UserFxCall>,
    /// A port's volume change ramps across the grain from the volume heard last (`tune
    /// ngs2_ramp`); false: it jumps at the grain's start.
    pub ramp: bool,
}

/// A render buffer: {address, size in bytes, waveform type (0x12 i16, 0x18 f32, …), channels}.
#[derive(Clone, Copy, Debug)]
pub struct Buffer {
    pub at: usize,
    pub size: usize,
    pub ty: u32,
    pub channels: u32,
}

impl Mixer {
    pub fn new(rate: u32) -> Mixer {
        Mixer { voices: BTreeMap::new(), rate, readable: |_, _| true, pitched_up: 0, largest_step: 0.0, user_fx: None, ramp: true }
    }

    /// One grain: every buffer is zeroed, then every mastering voice writes its buffer. UserFx
    /// handlers are called here through `user_fx`, with the mixer held: the library's own render
    /// (`ngs2::sceNgs2SystemRender`) goes through `begin`, `step` and `finish` instead, and calls
    /// them with NGS2's lock given up.
    ///
    /// # Safety
    /// Every buffer must be writable for its size, every block readable for its size.
    pub unsafe fn render(&mut self, grain: usize, buffers: &[Buffer]) {
        // SAFETY: the caller's.
        unsafe {
            let mut r = self.begin(grain, buffers);
            while let Step::UserFx(mut due) = self.step(&mut r) {
                if let Some(call) = self.user_fx {
                    run_user_fx(call, &mut due, r.rate);
                }
                self.user_fx_done(due);
            }
            self.finish(&r, buffers);
        }
    }

    /// A grain begun: every buffer zeroed, and the order its voices render in (each one's sources
    /// before it, from every mastering voice; then samplers nobody reads, which still play on so
    /// that their blocks finish in time).
    ///
    /// # Safety
    /// Every buffer must be writable for its size.
    pub unsafe fn begin(&mut self, grain: usize, buffers: &[Buffer]) -> Render {
        for b in buffers {
            if b.at != 0 {
                // SAFETY: the caller's.
                unsafe { std::ptr::write_bytes(::platform::guestspace::host(b.at as u64) as *mut u8, 0, b.size) };
            }
        }
        for v in self.voices.values_mut() {
            v.rendered = false;
            v.out.clear();
        }
        // Who sends into whom: (dest, source, port).
        let mut sends: BTreeMap<u64, Vec<(u64, usize)>> = BTreeMap::new();
        for (&h, v) in &self.voices {
            for (k, p) in v.ports.iter().enumerate() {
                if let Some(d) = p.dest {
                    sends.entry(d).or_default().push((h, k));
                }
            }
        }
        let mut order = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for (&m, _) in self.voices.iter().filter(|(_, v)| v.kind == Kind::Mastering) {
            sources_first(m, &sends, &mut seen, &mut order, 0);
        }
        for (&h, v) in &self.voices {
            if v.kind == Kind::Sampler && v.play == Play::Playing && !seen.contains(&h) {
                order.push(h);
            }
        }
        Render { order, next: 0, sends, grain, rate: self.rate }
    }

    /// Renders voices in `r`'s order until one's UserFx is due (its bus mixed, waiting for the
    /// handler: `user_fx_done` takes it back) or the grain's voices are all rendered. A voice
    /// gone or added meanwhile is skipped; a source not rendered gives nothing.
    ///
    /// # Safety
    /// Every block must be readable for its size.
    pub unsafe fn step(&mut self, r: &mut Render) -> Step {
        while let Some(&h) = r.order.get(r.next) {
            r.next += 1;
            // SAFETY: the caller's.
            if let Some(due) = unsafe { self.render_one(h, r) } {
                return Step::UserFx(due);
            }
        }
        Step::Done
    }

    /// A UserFx call's result back: the bus is the voice's grain, if the voice is still there with
    /// the same UserFx (it may have been released or set again while the handler ran).
    pub fn user_fx_done(&mut self, due: Due) {
        let Some(v) = self.voices.get_mut(&due.voice) else { return };
        if v.user_fx.is_some_and(|f| f.serial == due.fx.serial) && v.kind != Kind::Reverb && due.acc.iter().any(|&x| x != 0.0) {
            v.out = due.acc;
        }
    }

    /// The grain ended: every playing mastering voice into its buffer, the counts of the grain,
    /// and voices stopped this grain are Empty.
    ///
    /// # Safety
    /// Every buffer must be writable for its size.
    pub unsafe fn finish(&mut self, r: &Render, buffers: &[Buffer]) {
        for v in self.voices.values().filter(|v| v.kind == Kind::Mastering) {
            if v.rendered && v.play == Play::Playing && !v.out.is_empty() {
                if let Some(b) = buffers.get(v.output_id as usize) {
                    // SAFETY: the caller's.
                    unsafe { write_buffer(b, &v.out, v.channels as usize, r.grain) };
                }
            }
        }
        (self.pitched_up, self.largest_step) = (0, 0.0);
        for v in self.voices.values().filter(|v| v.kind == Kind::Sampler && v.play == Play::Playing) {
            let step = finite(v.ratio) * v.format.rate as f32 / self.rate.max(1) as f32;
            if step > 1.0 {
                self.pitched_up += 1;
                self.largest_step = self.largest_step.max(step);
            }
        }
        for v in self.voices.values_mut() {
            if v.play == Play::Stopped {
                v.play = Play::Empty;
            }
            v.play_pending = false;
        }
    }

    /// Renders voice `h` (once a grain) from its sources as they were rendered: a submixer with a
    /// UserFx that is called (`user_fx` set) gives its mixed bus back to be processed instead.
    unsafe fn render_one(&mut self, h: u64, r: &Render) -> Option<Due> {
        let grain = r.grain;
        let v = self.voices.get_mut(&h)?;
        if v.rendered {
            return None;
        }
        v.rendered = true;
        if v.play != Play::Playing {
            return None;
        }
        if v.kind == Kind::Sampler {
            let (rate, readable) = (self.rate, self.readable);
            // SAFETY: the caller's.
            unsafe { v.render_sampler(grain, rate, readable) };
            return None;
        }
        let dc = v.channels.max(1);
        let mut acc = vec![0.0f32; dc as usize * grain];
        let mut any = false;
        let mut heard: Vec<(u64, usize, f32)> = Vec::new();
        for &(s, k) in r.sends.get(&h).map(|x| x.as_slice()).unwrap_or(&[]) {
            let Some(src) = self.voices.get(&s) else { continue };
            let port = src.ports[k];
            if port.dest != Some(h) {
                continue;
            }
            if !src.rendered || src.out.is_empty() {
                // Silent: a change meanwhile is heard as set when its sound comes.
                heard.push((s, k, port.volume));
                continue;
            }
            if port.input != 0 {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| crate::warn!("ngs2: a patch into input {} of a voice: inputs other than 0 (a custom rack's buffers) are summed as input 0 (logged once)", port.input));
            }
            // The volume across the grain: from the one heard last to the one set (a jump without
            // the ramp, or on the port's first grain).
            let from = if self.ramp && port.heard.is_finite() { port.heard } else { port.volume };
            heard.push((s, k, port.volume));
            if port.volume == 0.0 && from == 0.0 {
                continue;
            }
            let ramp: Option<Vec<f32>> = (from != port.volume).then(|| (0..grain).map(|n| from + (port.volume - from) * (n + 1) as f32 / grain as f32).collect());
            let sc = (src.out.len() / grain) as u32;
            let m = usize::try_from(port.matrix).ok().and_then(|i| src.matrices.get(i)).filter(|m| !m.is_empty());
            let outs = m.map_or(dc, |m| dc.min((m.len() / sc.max(1) as usize) as u32));
            for d in 0..outs {
                for c in 0..sc {
                    let level = m.map_or_else(|| default_level(sc, c, dc, d), |m| m[(d * sc + c) as usize]);
                    if level == 0.0 {
                        continue;
                    }
                    let (o, i) = (d as usize * grain, c as usize * grain);
                    match &ramp {
                        Some(vol) => {
                            for n in 0..grain {
                                acc[o + n] += src.out[i + n] * level * vol[n];
                            }
                        }
                        None => {
                            let level = level * port.volume;
                            for n in 0..grain {
                                acc[o + n] += src.out[i + n] * level;
                            }
                        }
                    }
                    any = true;
                }
            }
        }
        for (s, k, vol) in heard {
            if let Some(src) = self.voices.get_mut(&s) {
                src.ports[k].heard = vol;
            }
        }
        let user_fx = self.user_fx.is_some();
        let v = self.voices.get_mut(&h).expect("looked up above");
        // The title's own processing of the bus, after its inputs are mixed: every grain it plays,
        // silent ones too (a meter or limiter keeps its time).
        if user_fx && v.kind == Kind::Submixer {
            if let Some(f) = v.user_fx.as_mut() {
                let fx = *f;
                f.first = false;
                return Some(Due { voice: h, fx, acc, channels: dc });
            }
        }
        // Reverb is dry for now: what goes into it gives nothing out.
        if any && v.kind != Kind::Reverb {
            v.out = acc;
        }
        None
    }
}

/// Voice `h`'s sources (through `sends`), theirs first, then `h`: each once (`seen`), at most 16
/// deep (a loop of patches renders once, as far as it goes).
fn sources_first(h: u64, sends: &BTreeMap<u64, Vec<(u64, usize)>>, seen: &mut std::collections::BTreeSet<u64>, order: &mut Vec<u64>, depth: u32) {
    if depth > 16 || !seen.insert(h) {
        return;
    }
    for &(s, _) in sends.get(&h).map(|x| x.as_slice()).unwrap_or(&[]) {
        sources_first(s, sends, seen, order, depth + 1);
    }
    order.push(h);
}

/// A grain under way (`Mixer::begin`): the voices in the order they render, the next one, who
/// sends into whom, the grain's frames and the output rate.
pub struct Render {
    order: Vec<u64>,
    next: usize,
    sends: BTreeMap<u64, Vec<(u64, usize)>>,
    pub grain: usize,
    pub rate: u32,
}

/// What `Mixer::step` stopped at.
pub enum Step {
    Done,
    UserFx(Due),
}

/// A submixer's bus waiting for its UserFx handler: the voice, the UserFx as it was taken (its
/// `first` as of this call), the mixed grain (planar) and its channels.
pub struct Due {
    pub voice: u64,
    pub fx: UserFx,
    pub acc: Vec<f32>,
    pub channels: u32,
}

/// Calls the UserFx handler of `due` on its bus through `call` (the bus changed in place).
pub unsafe fn run_user_fx(call: UserFxCall, due: &mut Due, rate: u32) {
    let grain = due.acc.len() / due.channels.max(1) as usize;
    let mut chans: Vec<*mut f32> = due.acc.chunks_exact_mut(grain.max(1)).map(|c| c.as_mut_ptr()).collect();
    let fx = due.fx;
    let mut ctx = UserFxContext {
        channel_data: chans.as_mut_ptr(),
        data: fx.data,
        flags: u32::from(fx.first),
        num_channels: due.channels,
        num_grain_samples: grain as u32,
        sample_rate: rate,
    };
    let t = std::time::Instant::now();
    // SAFETY: the caller's; the context and the channels live until the call returns.
    let r = unsafe { call(fx.handler, &mut ctx) };
    let ns = t.elapsed().as_nanos() as u64;
    USER_FX_STATS[0].fetch_add(1, Ordering::Relaxed);
    USER_FX_STATS[1].fetch_add(ns, Ordering::Relaxed);
    if USER_FX_STATS[2].fetch_max(ns, Ordering::Relaxed) < ns && ns > 2_000_000 {
        crate::warn!("ngs2: UserFx handler {:#x} took {:.3} ms on one grain (the longest so far)", fx.handler, ns as f64 / 1e6);
    }
    if r != 0 && USER_FX_STATS[3].fetch_add(1, Ordering::Relaxed) < 8 {
        crate::warn!("ngs2: UserFx handler {:#x} returned {r:#x}: its grain kept as it left it", fx.handler);
    }
    for c in due.acc.iter_mut() {
        *c = finite(*c);
    }
}

/// A mastering voice's grain into its buffer: its channels, at most the buffer's, the rest of
/// the buffer zero; i16 clamped, f32 as it is. One channel out of more: their mean.
unsafe fn write_buffer(b: &Buffer, out: &[f32], ch: usize, grain: usize) {
    let bc = b.channels.max(1) as usize;
    let bytes = pcm_bytes(b.ty);
    if b.at == 0 || bytes == 0 || b.size < bc * bytes * grain {
        return;
    }
    for n in 0..grain {
        for d in 0..bc {
            let s = if bc == 1 && ch > 1 {
                (0..ch).map(|c| out[c * grain + n]).sum::<f32>() / ch as f32
            } else if d < ch {
                out[d * grain + n]
            } else {
                0.0
            };
            let p = (::platform::guestspace::host(b.at as u64) as *mut u8).wrapping_add((n * bc + d) * bytes);
            // SAFETY: within the buffer's size (checked above).
            unsafe {
                match b.ty {
                    0x12 => (p as *mut i16).write_unaligned((s.clamp(-1.0, 1.0) * 32767.0).round() as i16),
                    0x18 => (p as *mut f32).write_unaligned(s),
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stereo PCM16 sampler → submixer → mastering (2 ch) → an f32 buffer: the samples come out
    /// as they went in (volume 1, default matrix), and the voice is Empty after its last block.
    #[test]
    fn pcm16_through_submix_and_mastering_comes_out_unchanged_and_the_voice_ends() {
        let pcm: Vec<i16> = (0..16).map(|k| (k * 1000) as i16).collect();
        let mut m = Mixer::new(48_000);
        let mut s = Voice::new(Kind::Sampler);
        s.setup(Format { ty: 0x12, channels: 2, rate: 48_000, config: 0 });
        s.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 32, repeats: 0, skip: 0, samples: 8, user: 7 }]);
        s.ports[0].dest = Some(2);
        let mut sub = Voice::new(Kind::Submixer);
        sub.ports[0].dest = Some(3);
        let mut ma = Voice::new(Kind::Mastering);
        ma.channels = 2;
        for v in [&mut s, &mut sub, &mut ma] {
            assert!(v.event(1));
        }
        assert_eq!(s.state_flags(), 1, "a PLAY reads as 1 until the render");
        m.voices.insert(1, s);
        m.voices.insert(2, sub);
        m.voices.insert(3, ma);
        let mut out = [9.0f32; 2 * 4];
        let b = [Buffer { at: out.as_mut_ptr() as usize, size: 32, ty: 0x18, channels: 2 }];
        unsafe { m.render(4, &b) };
        let want: Vec<f32> = pcm[..8].iter().map(|&x| x as f32 / 32768.0).collect();
        assert_eq!(out.to_vec(), want, "frames 0..4, interleaved");
        assert_eq!(m.voices[&1].state_flags(), 3, "playing after the render");
        assert_eq!(m.voices[&1].current_user, 7);
        unsafe { m.render(4, &b) };
        assert_eq!(out.to_vec(), pcm[8..16].iter().map(|&x| x as f32 / 32768.0).collect::<Vec<_>>());
        unsafe { m.render(4, &b) };
        assert_eq!(m.voices[&1].state_flags(), 0, "Empty once its blocks ran out");
        assert_eq!(m.voices[&1].decoded_samples, 8);
    }

    /// A submixer's UserFx is called once a grain after its inputs mix, with its channels, user
    /// data, grain and rate, flags 1 only on its first call; what it writes into the bus goes on
    /// (here it halves the sound), and it is called on silent grains too.
    /// Two channels of VAG in two joined blocks: the frames of one stream, the first ones dropped,
    /// the second block twice; then a block elsewhere starts from silence.
    #[test]
    fn vag_units_play_on_across_blocks_and_repeats() {
        use super::super::ngs2_vag::{decode, tests::{encode, tone}, TYPE, UNIT};
        let ends = [tone(28 * 6, 0.11), tone(28 * 6, 0.05)];
        let units: Vec<Vec<u8>> = ends.iter().zip([2, 4]).map(|(s, p)| encode(s, p, &mut [0; 4])).collect();
        let data: Vec<u8> = (0..6).flat_map(|k| units.iter().flat_map(move |u| u[k * UNIT..][..UNIT].to_vec())).collect();
        let mut h = [[0; 4]; 2];
        let mut want = Vec::new();
        for turn in [0, 1, 2, 3, 4, 5, 4, 5] {
            let s: Vec<[i16; 28]> = (0..2).map(|c| decode(data[(2 * turn + c) * UNIT..][..UNIT].try_into().unwrap(), &mut h[c])).collect();
            want.extend((0..28).flat_map(|k| [s[0][k], s[1][k]]).map(|x| x as f32 / 32768.0));
        }
        let mut v = Voice::new(Kind::Sampler);
        v.setup(Format { ty: TYPE, channels: 2, rate: 48_000, config: 0 });
        let b = |turn: usize, turns: usize, repeats: u32, skip: u32| Block { at: turn * 2 * UNIT, size: turns * 2 * UNIT, repeats, skip, samples: turns as u32 * 28 - skip, user: 0 };
        v.add_blocks(data.as_ptr() as usize, 4, &[b(0, 4, 0, 30), b(4, 2, 1, 0)]);
        unsafe { v.fill(10_000, |_, _| true) };
        assert_eq!(v.fifo, want[60..]);
        assert!(v.blocks.is_empty());
        v.fifo.clear();
        v.add_blocks(data.as_ptr() as usize, 4, &[b(0, 1, 0, 0)]);
        unsafe { v.fill(10, |_, _| true) };
        assert_eq!(v.fifo, want[..56]);
        // Not mapped, or too short for a turn: the block leaves, and nothing is read.
        v.add_blocks(data.as_ptr() as usize, 4, &[b(0, 1, u32::MAX, 0), Block { size: 2 * UNIT - 1, ..b(0, 1, u32::MAX, 0) }]);
        v.fifo.clear();
        unsafe { v.fill(10, |_, _| false) };
        assert!(v.fifo.is_empty() && v.blocks.is_empty());
    }

    #[test]
    fn a_submixers_user_fx_processes_the_bus_every_grain() {
        use std::sync::Mutex;
        static SEEN: Mutex<Vec<(u64, [u64; 3], u32, u32, u32, u32)>> = Mutex::new(Vec::new());
        unsafe fn halve(handler: u64, ctx: *mut UserFxContext) -> i32 {
            let c = unsafe { &mut *ctx };
            SEEN.lock().unwrap().push((handler, c.data, c.flags, c.num_channels, c.num_grain_samples, c.sample_rate));
            for ch in 0..c.num_channels as usize {
                let p = unsafe { *c.channel_data.add(ch) };
                for n in 0..c.num_grain_samples as usize {
                    unsafe { *p.add(n) *= 0.5 };
                }
            }
            0
        }
        let pcm: Vec<i16> = (0..8).map(|k| (k * 1000) as i16).collect();
        let mut m = Mixer::new(48_000);
        m.user_fx = Some(halve);
        let mut s = Voice::new(Kind::Sampler);
        s.setup(Format { ty: 0x12, channels: 2, rate: 48_000, config: 0 });
        s.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 16, repeats: 0, skip: 0, samples: 4, user: 0 }]);
        s.ports[0].dest = Some(2);
        let mut sub = Voice::new(Kind::Submixer);
        sub.ports[0].dest = Some(3);
        sub.user_fx = Some(UserFx { handler: 0x8001_939b0, data: [0x8010_8753e00, 0, 0], first: true, serial: 1 });
        let mut ma = Voice::new(Kind::Mastering);
        ma.channels = 2;
        for v in [&mut s, &mut sub, &mut ma] {
            assert!(v.event(1));
        }
        m.voices.insert(1, s);
        m.voices.insert(2, sub);
        m.voices.insert(3, ma);
        let mut out = [9.0f32; 2 * 4];
        let b = [Buffer { at: out.as_mut_ptr() as usize, size: 32, ty: 0x18, channels: 2 }];
        unsafe { m.render(4, &b) };
        let want: Vec<f32> = pcm.iter().map(|&x| x as f32 / 32768.0 * 0.5).collect();
        assert_eq!(out.to_vec(), want, "the bus halved by the title's handler");
        unsafe { m.render(4, &b) };
        assert_eq!(out, [0.0; 8], "silence after the block");
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen.len(), 2, "called on the silent grain too");
        assert_eq!(seen[0], (0x8001_939b0, [0x8010_8753e00, 0, 0], 1, 2, 4, 48_000));
        assert_eq!(seen[1].2, 0, "flags 0 after the first call");
    }

    /// A mono i16 buffer from a stereo master takes the mean; a matrix and a port volume apply;
    /// i16 clamps.
    #[test]
    fn matrix_volume_and_i16_clamp() {
        let pcm: [i16; 4] = [16384, -16384, 16384, -16384];
        let mut m = Mixer::new(48_000);
        let mut s = Voice::new(Kind::Sampler);
        s.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
        s.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 8, repeats: 0, skip: 0, samples: 4, user: 0 }]);
        s.ports[0] = Port { dest: Some(3), input: 0, volume: 4.0, matrix: 0, ..Port::default() };
        s.matrices[0] = vec![1.0, 0.0];
        let mut ma = Voice::new(Kind::Mastering);
        ma.channels = 2;
        s.event(1);
        ma.event(1);
        m.voices.insert(1, s);
        m.voices.insert(3, ma);
        let mut out = [0i16; 2];
        let b = [Buffer { at: out.as_mut_ptr() as usize, size: 4, ty: 0x12, channels: 1 }];
        unsafe { m.render(2, &b) };
        // left = ±0.5 × 4 = ±2.0, right 0: the mean ±1.0 → ±32767.
        assert_eq!(out, [32767, -32767]);
    }

    /// A port's volume change ramps across the next grain from the volume heard (the first grain
    /// at its volume; the ramp's last frame at the new one), and jumps with the ramp off.
    #[test]
    fn a_volume_change_ramps_across_the_grain() {
        let pcm = [16384i16; 12];
        let run = |ramp: bool| {
            let mut m = Mixer::new(48_000);
            m.ramp = ramp;
            let mut s = Voice::new(Kind::Sampler);
            s.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
            s.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 24, repeats: 0, skip: 0, samples: 12, user: 0 }]);
            s.ports[0] = Port { dest: Some(3), matrix: 0, ..Port::default() };
            s.matrices[0] = vec![1.0];
            let mut ma = Voice::new(Kind::Mastering);
            ma.channels = 1;
            s.event(1);
            ma.event(1);
            m.voices.insert(1, s);
            m.voices.insert(3, ma);
            let mut out = [0.0f32; 4];
            let b = [Buffer { at: out.as_mut_ptr() as usize, size: 16, ty: 0x18, channels: 1 }];
            let mut got = Vec::new();
            unsafe { m.render(4, &b) };
            got.extend(out);
            m.voices.get_mut(&1).unwrap().ports[0].volume = 0.0;
            unsafe { m.render(4, &b) };
            got.extend(out);
            unsafe { m.render(4, &b) };
            got.extend(out);
            got
        };
        assert_eq!(run(true), [0.5, 0.5, 0.5, 0.5, 0.375, 0.25, 0.125, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert_eq!(run(false), [0.5, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    /// The volume heard is forgotten when a voice starts a new sound (a PLAY that starts it, a
    /// setup), and while its source is silent it follows the volume set.
    #[test]
    fn a_new_sound_ramps_from_nothing_and_silence_follows_the_volume() {
        let mut v = Voice::new(Kind::Sampler);
        v.ports[0].heard = 0.3;
        assert!(v.event(1));
        assert!(v.ports[0].heard.is_nan(), "PLAY starting the voice");
        v.ports[0].heard = 0.3;
        assert!(v.event(1));
        assert_eq!(v.ports[0].heard, 0.3, "a PLAY while it plays starts nothing new");
        v.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
        assert!(v.ports[0].heard.is_nan(), "setup");
        let mut m = Mixer::new(48_000);
        v.ports[0] = Port { dest: Some(3), volume: 0.5, heard: 1.0, ..Port::default() };
        let mut ma = Voice::new(Kind::Mastering);
        ma.channels = 1;
        ma.event(1);
        m.voices.insert(1, v);
        m.voices.insert(3, ma);
        let mut out = [0.0f32; 4];
        let b = [Buffer { at: out.as_mut_ptr() as usize, size: 16, ty: 0x18, channels: 1 }];
        unsafe { m.render(4, &b) };
        assert_eq!(m.voices[&1].ports[0].heard, 0.5, "a silent source's port follows its volume");
    }

    /// Repeats play a block again; a type not decoded here still takes its frames (silence).
    #[test]
    fn repeats_and_undecoded_types_keep_time() {
        let pcm: [i16; 2] = [100, 200];
        let mut v = Voice::new(Kind::Sampler);
        v.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
        v.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 4, repeats: 1, skip: 0, samples: 2, user: 0 }]);
        unsafe { v.fill(5, |_, _| true) };
        assert_eq!(v.fifo, [100.0 / 32768.0, 200.0 / 32768.0, 100.0 / 32768.0, 200.0 / 32768.0]);
        let mut w = Voice::new(Kind::Sampler);
        w.setup(Format { ty: 0x44, channels: 2, rate: 48_000, config: 0 });
        w.add_blocks(0x1000, 4, &[Block { at: 0, size: 512, repeats: 0, skip: 0, samples: 960, user: 0 }]);
        unsafe { w.fill(1000, |_, _| true) };
        assert_eq!((w.fifo.len(), w.decoded_samples, w.blocks.len()), (2 * 960, 960, 0));
        assert!(w.fifo.iter().all(|&x| x == 0.0));
    }

    /// A block whose data is not mapped at render time gives silence and keeps time; a block of
    /// no frames with repeats leaves no plays behind for the next block; garbage rates clamp.
    #[test]
    fn unmapped_data_is_silence_empty_blocks_leave_no_plays_and_rates_clamp() {
        let pcm: [i16; 2] = [1000, 2000];
        let mut v = Voice::new(Kind::Sampler);
        v.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
        v.add_blocks(pcm.as_ptr() as usize, 4, &[Block { at: 0, size: 4, repeats: 0, skip: 0, samples: 2, user: 0 }]);
        unsafe { v.fill(2, |_, _| false) };
        assert_eq!((v.fifo.as_slice(), v.decoded_samples), ([0.0f32, 0.0].as_slice(), 2));
        let mut w = Voice::new(Kind::Sampler);
        w.setup(Format { ty: 0x12, channels: 1, rate: 48_000, config: 0 });
        let empty = Block { at: 0, size: 0, repeats: 3, skip: 0, samples: 0, user: 0 };
        let once = Block { at: 0, size: 4, repeats: 1, skip: 0, samples: 2, user: 0 };
        w.add_blocks(pcm.as_ptr() as usize, 4, &[empty, once]);
        unsafe { w.fill(8, |_, _| true) };
        assert_eq!(w.fifo.len(), 4, "the second block plays twice (1 + 1 repeat), the empty one not at all");
        let mut g = Voice::new(Kind::Sampler);
        g.setup(Format { ty: 0x12, channels: 99, rate: u32::MAX, config: 0 });
        assert_eq!((g.format.channels, g.format.rate), (8, 768_000));
        assert_eq!((finite(f32::NAN), finite(f32::INFINITY), finite(0.5)), (0.0, 0.0, 0.5));
    }

    /// Opus packets: a chain of {u16 length, packet}; 1-byte packets (TOC 0xfc, a 20 ms stereo
    /// CELT frame with no data) decode to 960 frames each; the skip drops the first frames and
    /// the samples end the block; a packet running past the block ends it.
    #[test]
    fn opus_packets_decode_with_pre_skip_and_length() {
        let chain: Vec<u8> = [1u8, 0, 0xfc].repeat(4);
        let mut v = Voice::new(Kind::Sampler);
        v.setup(Format { ty: OPUS_PACKETS, channels: 2, rate: 48_000, config: 0 });
        v.add_blocks(chain.as_ptr() as usize, 4, &[Block { at: 0, size: chain.len(), repeats: 0, skip: 312, samples: 2000, user: 5 }]);
        unsafe { v.fill(10_000, |_, _| true) };
        assert_eq!((v.decoded_samples, v.fifo.len(), v.blocks.len()), (2000, 4000, 0), "960 × 3 − 312 > 2000: the samples end it");
        assert_eq!(v.decoded_bytes, 9, "three packets were needed");
        let mut w = Voice::new(Kind::Sampler);
        w.setup(Format { ty: OPUS_PACKETS, channels: 2, rate: 48_000, config: 0 });
        // A stream's blocks split packets anywhere, even inside a length: three 1-byte packets
        // cut into blocks of 2, 4 and 3 bytes decode as three.
        let stream = [1u8, 0, 0xfc, 1, 0, 0xfc, 1, 0, 0xfc];
        let base = stream.as_ptr() as usize;
        let cut = |at: usize, size: usize| Block { at, size, repeats: 0, skip: 0, samples: 0, user: 0 };
        w.add_blocks(base, 4, &[cut(0, 2), cut(2, 4), cut(6, 3)]);
        unsafe { w.fill(10_000, |_, _| true) };
        assert_eq!((w.decoded_samples, w.blocks.len(), w.decoded_bytes), (3 * 960, 0, 9), "packets across block ends");
        // A packet whose rest never comes gives nothing (the voice runs out of blocks).
        let mut x = Voice::new(Kind::Sampler);
        x.setup(Format { ty: OPUS_PACKETS, channels: 2, rate: 48_000, config: 0 });
        let half = [1u8, 0, 0xfc, 200, 0, 0xfc];
        x.add_blocks(half.as_ptr() as usize, 4, &[cut(0, half.len())]);
        unsafe { x.fill(10_000, |_, _| true) };
        assert_eq!((x.decoded_samples, x.blocks.len()), (960, 0));
        // An endless block whose one packet is all pre-skip gives no frames: it leaves, no loop.
        let mut e = Voice::new(Kind::Sampler);
        e.setup(Format { ty: OPUS_PACKETS, channels: 2, rate: 48_000, config: 0 });
        let one = [1u8, 0, 0xfc];
        e.add_blocks(one.as_ptr() as usize, 4, &[Block { at: 0, size: 3, repeats: u32::MAX, skip: 5000, samples: 0, user: 0 }]);
        unsafe { e.fill(100, |_, _| true) };
        assert_eq!((e.decoded_samples, e.blocks.len()), (0, 0));
    }

    /// A 440 Hz tone at 32 kHz through the resampler to 48 kHz: its first image (32,000 − 440
    /// Hz, heard at 48,000 − 31,560 = 16,440 Hz) more than 70 dB below the tone.
    #[test]
    fn the_resampler_leaves_no_image_above_minus_70_db() {
        let n_in = 32_000 * 2;
        let tone: Vec<f32> = (0..n_in).map(|k| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * k as f64 / 32_000.0).sin() as f32).collect();
        let mut v = Voice::new(Kind::Sampler);
        v.setup(Format { ty: 0x18, channels: 1, rate: 32_000, config: 0 });
        v.add_blocks(tone.as_ptr() as usize, 4, &[Block { at: 0, size: n_in * 4, repeats: 0, skip: 0, samples: n_in as u32, user: 0 }]);
        v.play = Play::Playing;
        let mut out = Vec::new();
        for _ in 0..300 {
            unsafe { v.render_sampler(256, 48_000, |_, _| true) };
            out.extend_from_slice(&v.out);
        }
        let seg = &out[48_000..48_000 + 16_384];
        let level = |f: f64| {
            let w = 2.0 * std::f64::consts::PI * f / 48_000.0;
            let (mut re, mut im) = (0f64, 0f64);
            for (k, &x) in seg.iter().enumerate() {
                let hann = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / seg.len() as f64).cos();
                re += x as f64 * hann * (w * k as f64).cos();
                im += x as f64 * hann * (w * k as f64).sin();
            }
            (re * re + im * im).sqrt()
        };
        let (tone_level, image) = (level(440.0), level(16_440.0));
        let db = 20.0 * (image / tone_level).log10();
        assert!(tone_level > 1000.0, "the tone is there: {tone_level}");
        assert!(db < -70.0, "the image at {db:.1} dB");
    }

    #[test]
    fn events_follow_the_library() {
        let mut v = Voice::new(Kind::Sampler);
        assert!(v.event(1) && v.play == Play::Playing);
        assert!(v.event(16) && v.play == Play::Paused);
        assert!(v.event(32) && v.play == Play::Playing);
        assert!(v.event(2) && v.play == Play::Stopped);
        assert!(v.event(8) && v.play == Play::Empty);
        assert!(!v.event(3));
    }
}
