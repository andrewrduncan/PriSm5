//! libSceNgs2, the console's software synthesizer (#57): systems, racks and voices take their
//! params and commands into the mixer (ngs2_mix.rs: samplers → submixers → mastering → the render
//! buffers), and voices report their states from it. PCM samplers sound; other waveform types keep
//! their time in silence until their decoders come. Reverb is dry; filters, envelopes and custom
//! racks' modules are not implemented (unknown params and commands are logged once each).

use crate::hle::{Registry, stub_log};
use crate::{reg, sysv};
use super::ngs2_mix::{finite, Block, Buffer, Format, Kind, Mixer, Play, Voice};
use parking_lot::Mutex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

const ERR_INVALID_OUT_ADDRESS: i32 = 0x804A_0053u32 as i32;
const ERR_INVALID_BUFFER_INFO: i32 = 0x804A_0207u32 as i32;
const ERR_INVALID_SYSTEM_HANDLE: i32 = 0x804A_0230u32 as i32;
const ERR_INVALID_RACK_HANDLE: i32 = 0x804A_0261u32 as i32;
const ERR_INVALID_VOICE_HANDLE: i32 = 0x804A_0300u32 as i32;
const ERR_INVALID_PAN_UNIT_ANGLE: i32 = 0x804A_8450u32 as i32;
const ERR_INVALID_PAN_SPEAKER: i32 = 0x804A_8451u32 as i32;
const ERR_INVALID_PAN_MATRIX_FORMAT: i32 = 0x804A_8452u32 as i32;
const ERR_INVALID_PAN_WORK: i32 = 0x804A_8453u32 as i32;
const ERR_INVALID_PAN_PARAM: i32 = 0x804A_8454u32 as i32;
const ERR_INVALID_NUM_CHANNELS: i32 = 0x804A_8052u32 as i32;

/// A system's options (`sceNgs2SystemResetOption`): 144 bytes, {size: u64, name[64],
/// job scheduler options [u64; 4], flags, the largest and the usual grain in samples, the
/// sample rate, the most channels a voice has, reserved [u32; 5]}.
const SYSTEM_OPTION_BYTES: usize = 144;

/// The panner's work area (`sceNgs2PanInit`): speaker angles [f32; 8] (the first again, a turn
/// on, after the last), the unit of a turn (360 or 2π), the speaker count; 40 bytes.
#[repr(C)]
struct PanWork {
    angles: [f32; 8],
    unit: f32,
    speakers: u32,
}

/// Speaker counts the panner lays out (stereo, quad, 5 and 7 around the listener), and their
/// usual angles in degrees from the front, clockwise.
fn pan_layout(speakers: u32) -> Option<&'static [f32]> {
    match speakers {
        2 => Some(&[90.0, 270.0]),
        4 => Some(&[40.0, 110.0, 250.0, 320.0]),
        5 => Some(&[0.0, 40.0, 110.0, 250.0, 320.0]),
        7 => Some(&[0.0, 40.0, 110.0, 150.0, 210.0, 250.0, 320.0]),
        _ => None,
    }
}

fn pan_unit(unit: f32) -> bool {
    unit == 360.0 || unit == std::f32::consts::TAU
}

/// What a handle names; a rack and a voice with the handle above them.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Obj {
    System,
    Rack(u64),
    Voice(u64, u32),
}

/// Handles by number. They are never reused, so a stale one is refused.
struct Objects {
    next: u64,
    map: BTreeMap<u64, Obj>,
}

static OBJECTS: Mutex<Objects> = Mutex::new(Objects::new());

/// The mixers by system handle, and each rack's system and kind: NGS2's own lock, taken on the
/// title's audio and game threads only (never by the graphics threads).
struct Mix {
    systems: BTreeMap<u64, (Mixer, usize)>,
    racks: BTreeMap<u64, (u64, Kind)>,
    voices: BTreeMap<u64, u64>,
}

static MIX: Mutex<Mix> = Mutex::new(Mix { systems: BTreeMap::new(), racks: BTreeMap::new(), voices: BTreeMap::new() });

/// Grains rendered, the time they took (ns), and the longest one.
static GRAINS: AtomicU64 = AtomicU64::new(0);
static GRAIN_NS: AtomicU64 = AtomicU64::new(0);
static GRAIN_MAX_NS: AtomicU64 = AtomicU64::new(0);
/// Voices playing at the last render: samplers, submixers, mastering (a mixer voice renders only
/// after a PLAY, as in the library; without one its sources are not heard).
static PITCHED_UP: AtomicU64 = AtomicU64::new(0);
static LARGEST_STEP: AtomicU64 = AtomicU64::new(0);

/// `DS_NGS2_MIX=0`: no mixing, every render buffer silent (as before the mixer): the other side
/// of a speed pair.
fn mixing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NGS2_MIX").as_deref() != Ok("0"))
}

static PLAYING: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// The status line: grains, the mean and longest time a grain took, voices playing.
pub fn status() -> String {
    let n = GRAINS.load(Ordering::Relaxed);
    if n == 0 {
        return String::new();
    }
    format!(
        "    ngs2: {} grain(s) rendered, {:.3} ms each on average, {:.3} ms the longest; playing at the last: {} sampler, {} submixer, {} mastering voice(s), {} sampler(s) pitched up (largest step {:.3}); {} block read(s) not mapped{}\n",
        n,
        GRAIN_NS.load(Ordering::Relaxed) as f64 / n as f64 / 1e6,
        GRAIN_MAX_NS.load(Ordering::Relaxed) as f64 / 1e6,
        PLAYING[0].load(Ordering::Relaxed),
        PLAYING[1].load(Ordering::Relaxed),
        PLAYING[2].load(Ordering::Relaxed),
        PITCHED_UP.load(Ordering::Relaxed),
        f32::from_bits(LARGEST_STEP.load(Ordering::Relaxed) as u32),
        super::ngs2_mix::UNREADABLE.load(Ordering::Relaxed),
        if mixing() { "" } else { " (DS_NGS2_MIX=0: not mixed, silent)" }
    )
}

/// An id not handled here, logged once with its size (param or command).
fn unknown(what: &str, id: u32, size: u32) {
    static SEEN: Mutex<Vec<(u32, bool)>> = Mutex::new(Vec::new());
    let cmd = what == "command";
    let mut g = SEEN.lock();
    if !g.contains(&(id, cmd)) {
        g.push((id, cmd));
        crate::warn!("ngs2: {what} {id:#010x} (size {size}) not handled: ignored");
    }
}

/// The raw words of the first 4 params of an id not handled here (to read their layout).
unsafe fn raw_once(id: u32, p: *const u8, size: usize) {
    static SEEN: Mutex<Vec<(u32, u32)>> = Mutex::new(Vec::new());
    let mut g = SEEN.lock();
    let n = match g.iter_mut().find(|(i, _)| *i == id) {
        Some((_, n)) => { *n += 1; *n }
        None => { g.push((id, 1)); 1 }
    };
    drop(g);
    if n <= 4 {
        let words: Vec<String> = std::slice::from_raw_parts(p, size.clamp(8, 64)).chunks(4).map(|w| w.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()).collect();
        crate::info!("ngs2: param {id:#010x} #{n} raw (u32 words): {}", words.join(" "));
        // Its first 8-byte field read as a pointer: 64 bytes there, if mapped.
        if size >= 16 {
            let at = (p.add(8) as *const u64).read_unaligned() as usize;
            if guest_readable(at, 64) {
                let there: Vec<String> = std::slice::from_raw_parts(at as *const u8, 64).chunks(4).map(|w| w.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()).collect();
                crate::info!("ngs2: param {id:#010x} #{n}: 64 bytes at {at:#x}: {}", there.join(" "));
            }
        }
    }
}

impl Mix {
    fn voice(&mut self, h: u64) -> Option<&mut Voice> {
        let sys = *self.voices.get(&h)?;
        self.systems.get_mut(&sys)?.0.voices.get_mut(&h)
    }
}

/// The bytes a param of `id` needs, header included (its fields are read at fixed offsets);
/// None for an id not handled here.
fn param_size(id: u32) -> Option<u32> {
    Some(match id {
        0x0000_0001 | 0x0000_0005 => 24,
        0x0000_0002 | 0x0000_0003 | 0x0000_0004 | 0x2000_0000 | 0x3000_0000 => 16,
        0x0000_0006 | 0x1000_0005 | 0x3000_0005 => 12,
        0x1000_0000 => 24,
        0x1000_0001 => 32,
        _ => return None,
    })
}

/// Whether the guest range can be read now, from the memory map's per-thread cache when the
/// mappings have not changed (the audio thread checks each block it reads, every grain).
fn guest_readable(a: usize, len: usize) -> bool {
    let (a, len) = (a as u64, len as u64);
    a >= 0x10000 && a.checked_add(len).is_some() && crate::mem::readable_span(a).is_some_and(|(lo, hi)| lo <= a && a + len <= hi)
}

/// Applies one VoiceControl param to its voice; false where the id is not known or the param
/// is smaller than its fields.
unsafe fn apply_param(v: &mut Voice, id: u32, p: *const u8, size: u32) -> bool {
    if param_size(id).is_none_or(|need| size < need) {
        return false;
    }
    let u = |k: usize| (p.add(8 + 4 * k) as *const u32).read_unaligned();
    let q = |k: usize| (p.add(8 + 8 * k) as *const u64).read_unaligned();
    let ports = super::ngs2_mix::PORTS as u32;
    match id {
        0x0000_0001 => {
            let (m, n, levels) = (u(0) as usize, u(1) as usize, q(1) as *const f32);
            if m < v.matrices.len() && !levels.is_null() {
                v.matrices[m] = std::slice::from_raw_parts(levels, n.min(64)).iter().map(|&x| finite(x)).collect();
            }
        }
        0x0000_0002 if u(0) < ports => v.ports[u(0) as usize].volume = finite(f32::from_bits(u(1))),
        0x0000_0003 if u(0) < ports => v.ports[u(0) as usize].matrix = u(1) as i32,
        0x0000_0004 => {}
        0x0000_0005 if u(0) < ports => {
            let d = q(1);
            v.ports[u(0) as usize].dest = (d != 0).then_some(d);
            v.ports[u(0) as usize].input = u(1);
        }
        0x0000_0006 => {
            if !v.event(u(0)) {
                unknown("event", u(0), size);
            }
        }
        0x1000_0000 if v.kind == Kind::Sampler => v.setup(Format { ty: u(0), channels: u(1), rate: u(2), config: u(3) }),
        0x1000_0001 if v.kind == Kind::Sampler => {
            let (data, flags, count, list) = (q(0) as usize, u(2), u(3) as usize, q(2) as *const u8);
            let blocks: Vec<Block> = (0..count.min(64))
                .map(|k| {
                    let b = list.add(k * 40);
                    let w = |o: usize| (b.add(o) as *const u32).read_unaligned();
                    Block { at: (b as *const u64).read_unaligned() as usize, size: (b.add(8) as *const u64).read_unaligned() as usize, repeats: w(16), skip: w(20), samples: w(24), user: (b.add(32) as *const u64).read_unaligned() }
                })
                .collect();
            if !list.is_null() || count == 0 {
                v.add_blocks(data, flags, &blocks);
            }
        }
        0x1000_0005 if v.kind == Kind::Sampler => {
            let r = f32::from_bits(u(0));
            if r > 0.0 && r < 16.0 {
                v.ratio = r;
            }
        }
        0x2000_0000 | 0x3000_0000 if matches!(v.kind, Kind::Submixer | Kind::Mastering) => v.channels = u(0).clamp(1, 8),
        0x3000_0005 if v.kind == Kind::Mastering => v.output_id = u(0),
        _ => return false,
    }
    true
}

impl Objects {
    const fn new() -> Objects {
        Objects { next: 0x4E47_0000_0010, map: BTreeMap::new() }
    }
    fn add(&mut self, o: Obj) -> u64 {
        let h = self.next;
        self.next += 0x10;
        self.map.insert(h, o);
        h
    }
    fn is_system(&self, h: u64) -> bool {
        self.map.get(&h) == Some(&Obj::System)
    }
    fn is_rack(&self, h: u64) -> bool {
        matches!(self.map.get(&h), Some(Obj::Rack(_)))
    }
    fn is_voice(&self, h: u64) -> bool {
        matches!(self.map.get(&h), Some(Obj::Voice(..)))
    }
    /// A rack's voice: the same handle each time it is asked for.
    fn voice(&mut self, rack: u64, index: u32) -> u64 {
        let v = Obj::Voice(rack, index);
        match self.map.iter().find(|(_, o)| **o == v) {
            Some((&h, _)) => h,
            None => self.add(v),
        }
    }
    fn remove_rack(&mut self, rack: u64) {
        self.map.retain(|&h, o| h != rack && !matches!(o, Obj::Voice(r, _) if *r == rack));
    }
    fn remove_system(&mut self, system: u64) {
        let racks: Vec<u64> = self.map.iter().filter(|(_, o)| **o == Obj::Rack(system)).map(|(&h, _)| h).collect();
        for r in racks {
            self.remove_rack(r);
        }
        self.map.remove(&system);
    }
}

/// `DS_NGS2_TRACE=1` (step 0 of NGS2's sound, #57): the arguments as the title passes them, raw:
/// per call kind and first word a count, and the first `TRACE_EACH` of each as hex (no decoding:
/// the layouts are read from these). `trace_line` gives the counts once a second at most.
fn tracing() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NGS2_TRACE").as_deref() == Ok("1"))
}

const TRACE_EACH: u64 = 6;

static TRACE: Mutex<BTreeMap<(&'static str, u64), u64>> = Mutex::new(BTreeMap::new());

/// Counts a call of `kind` keyed by `key`; logs `bytes` at `p` (and `extra`) for the first few.
unsafe fn trace(kind: &'static str, key: u64, p: *const u8, bytes: usize, extra: std::fmt::Arguments) {
    let n = {
        let mut g = TRACE.lock();
        let c = g.entry((kind, key)).or_insert(0);
        *c += 1;
        *c
    };
    if n <= TRACE_EACH {
        let hex = if p.is_null() || bytes == 0 {
            String::from("-")
        } else {
            // SAFETY: the title's own argument block, read as far as the call's own size says.
            std::slice::from_raw_parts(p, bytes).chunks(4).map(|w| w.iter().rev().map(|b| format!("{b:02x}")).collect::<String>()).collect::<Vec<_>>().join(" ")
        };
        crate::info!("ngs2 trace {kind} key {key:#x} #{n}: {extra}; bytes (u32 words, little end): {hex}");
    }
    trace_line();
}

/// The trace's counts, once a second at most.
fn trace_line() {
    static LAST: Mutex<Option<std::time::Instant>> = Mutex::new(None);
    let mut l = LAST.lock();
    if l.is_some_and(|t| t.elapsed().as_secs() < 1) {
        return;
    }
    *l = Some(std::time::Instant::now());
    drop(l);
    let g = TRACE.lock();
    let list: Vec<String> = g.iter().map(|((k, key), n)| format!("{k} {key:#x}: {n}")).collect();
    crate::info!("ngs2 trace counts: {}", list.join(", "));
}

/// `DS_NGS2_DUMP=<folder>` with the trace: the first block of each of the first two voices that
/// add blocks, whole up to 8 KiB, as `<folder>/voice-<handle>-block-<n>.bin` (two blocks a
/// voice), to tell a waveform type's codec from its bytes. The files stay on this machine.
unsafe fn dump_block(voice: u64, at: *const u8, size: usize) {
    static DUMPED: Mutex<Vec<(u64, u32)>> = Mutex::new(Vec::new());
    let Ok(dir) = std::env::var("DS_NGS2_DUMP") else { return };
    let n = {
        let mut g = DUMPED.lock();
        let voices = g.len();
        match g.iter_mut().find(|(v, _)| *v == voice) {
            Some((_, n)) if *n < 2 => {
                *n += 1;
                *n
            }
            None if voices < 2 => {
                g.push((voice, 1));
                1
            }
            _ => return,
        }
    };
    let len = size.min(8192);
    // SAFETY: the title's waveform data, as long as its block says.
    let bytes = std::slice::from_raw_parts(at, len);
    let path = format!("{dir}/voice-{voice:x}-block-{n}.bin");
    let r = std::fs::write(&path, bytes);
    crate::info!("ngs2 dump {path}: {len} of {size} bytes ({r:?})");
}

/// The trace of one VoiceControl: its chain of params {u16 size, s16 next (bytes to the next
/// param, 0 at the last), u32 id, payload}, each by id; a sampler setup (0x10000000) counted by
/// its waveform type; a waveform block list (0x10000001: {data, u32 flags, u32 count, blocks})
/// with its blocks (40 bytes each) and the first 64 bytes of the data at the first block.
unsafe fn trace_params(voice: u64, params: *const u8) {
    let mut p = params;
    for _ in 0..16 {
        let (size, next, id) = ((p as *const u16).read_unaligned(), (p.add(2) as *const i16).read_unaligned(), (p.add(4) as *const u32).read_unaligned());
        let shown = (size as usize).clamp(8, 64);
        trace("VoiceControl", id as u64, p, shown, format_args!("voice {voice:#x}, size {size}, next {next}"));
        if id == 0x1000_0000 {
            let ty = (p.add(8) as *const u32).read_unaligned();
            trace("SamplerSetup type", ty as u64, p.add(8), 32, format_args!("voice {voice:#x}"));
        }
        if id == 0x1000_0001 && size >= 32 {
            let data = (p.add(8) as *const u64).read_unaligned() as *const u8;
            let count = (p.add(20) as *const u32).read_unaligned();
            let blocks = (p.add(24) as *const u64).read_unaligned() as *const u8;
            if !blocks.is_null() && count > 0 {
                trace("WaveformBlocks list", count as u64, blocks, count.min(4) as usize * 40, format_args!("voice {voice:#x}, data {data:p} (40 bytes per block)"));
                let off = (blocks as *const u64).read_unaligned() as usize;
                if !data.is_null() {
                    trace("WaveformBlocks data", count as u64, data.add(off), 64, format_args!("voice {voice:#x}, data {data:p} + first block's offset {off:#x}"));
                    dump_block(voice, data.add(off), (blocks.add(8) as *const u64).read_unaligned() as usize);
                }
            }
        }
        if next <= 0 {
            break;
        }
        p = p.offset(next as isize);
    }
}

sysv! {
    fn sceNgs2SystemCreateWithAllocator(option: *const u8, allocator: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        *out = OBJECTS.lock().add(Obj::System);
        // The option's usual grain and rate (NULL: 256 samples at 48 kHz).
        let (grain, rate) = if option.is_null() { (256, 48_000) } else {
            let w = option.add(8 + 64 + 32 + 4) as *const u32;
            (w.add(1).read_unaligned().clamp(64, 1024) as usize, w.add(2).read_unaligned().clamp(8_000, 192_000))
        };
        // The resampler's kernel is made here, not in a grain.
        super::ngs2_mix::kernel();
        let mut mx = Mixer::new(rate);
        mx.readable = guest_readable;
        MIX.lock().systems.insert(*out, (mx, grain));
        if tracing() { trace("SystemCreate option", 0, option, if option.is_null() { 0 } else { SYSTEM_OPTION_BYTES }, format_args!("allocator {allocator:p}, handle {:#x}", *out)); }
        0
    }
    fn sceNgs2SystemDestroy(system: u64, out: *mut u8) -> i32 {
        let mut g = OBJECTS.lock();
        if !g.is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        g.remove_system(system);
        let mut m = MIX.lock();
        m.systems.remove(&system);
        m.racks.retain(|_, (s, _)| *s != system);
        m.voices.retain(|_, s| *s != system);
        0
    }
    fn sceNgs2RackCreateWithAllocator(system: u64, id: u32, option: *const u8, allocator: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let mut g = OBJECTS.lock();
        if !g.is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        *out = g.add(Obj::Rack(system));
        let h = *out;
        drop(g);
        MIX.lock().racks.insert(h, (system, Kind::of_rack(id)));
        if tracing() { trace("RackCreate", id as u64, option, if option.is_null() { 0 } else { 128 }, format_args!("system {system:#x}, rack id {id:#x}, handle {h:#x} (option's first 128 bytes)")); }
        0
    }
    fn sceNgs2RackDestroy(rack: u64, out: *mut u8) -> i32 {
        let mut g = OBJECTS.lock();
        if !g.is_rack(rack) { return ERR_INVALID_RACK_HANDLE; }
        let gone: Vec<u64> = g.map.iter().filter(|(_, o)| matches!(o, Obj::Voice(r, _) if *r == rack)).map(|(&h, _)| h).collect();
        g.remove_rack(rack);
        drop(g);
        let mut m = MIX.lock();
        m.racks.remove(&rack);
        for h in gone {
            if let Some(sys) = m.voices.remove(&h) {
                if let Some((mx, _)) = m.systems.get_mut(&sys) { mx.voices.remove(&h); }
            }
        }
        0
    }
    fn sceNgs2RackGetVoiceHandle(rack: u64, index: u32, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let mut g = OBJECTS.lock();
        if !g.is_rack(rack) { return ERR_INVALID_RACK_HANDLE; }
        *out = g.voice(rack, index);
        let h = *out;
        drop(g);
        let mut m = MIX.lock();
        if let Some(&(sys, kind)) = m.racks.get(&rack) {
            m.voices.insert(h, sys);
            if let Some((mx, _)) = m.systems.get_mut(&sys) {
                mx.voices.entry(h).or_insert_with(|| {
                    let mut v = Voice::new(kind);
                    v.handle = h;
                    v
                });
            }
        }
        0
    }
    fn sceNgs2VoiceControl(voice: u64, params: *const u8) -> i32 {
        if tracing() && !params.is_null() { trace_params(voice, params); }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        if params.is_null() { return 0; }
        let mut m = MIX.lock();
        let Some(v) = m.voice(voice) else { return 0 };
        let mut p = params;
        for _ in 0..64 {
            let (size, next, id) = ((p as *const u16).read_unaligned(), (p.add(2) as *const i16).read_unaligned(), (p.add(4) as *const u32).read_unaligned());
            if !apply_param(v, id, p, size as u32) {
                unknown("param", id, size as u32);
                raw_once(id, p, size as usize);
            }
            if next <= 0 { break; }
            p = p.offset(next as isize);
        }
        0
    }
    fn sceNgs2VoiceRunCommands(voice: u64, commands: *const u8, num: u32) -> i32 {
        if tracing() && !commands.is_null() { trace("VoiceRunCommands", (commands as *const u32).read_unaligned() as u64, commands, (num as usize).clamp(1, 8) * 32, format_args!("voice {voice:#x}, num {num} (32 bytes per command shown, at most 8; key = the first word)")); }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        if commands.is_null() { return 0; }
        let mut m = MIX.lock();
        let Some(v) = m.voice(voice) else { return 0 };
        // Commands of 16 bytes: {u32 id (low 24 bits the command, the top 8 a port or matrix), u8
        // flags, u8 type, u16 count, the value (u32, i32, f32 or a pointer to levels)}.
        for k in 0..num as usize {
            let c = commands.add(k * 16);
            let id = (c as *const u32).read_unaligned();
            let count = (c.add(6) as *const u16).read_unaligned() as usize;
            let (value, index) = ((c.add(8) as *const u64).read_unaligned(), (id >> 24) as usize);
            match id & 0xff_ffff {
                2 => { if !v.event(value as u32) { unknown("event", value as u32, 16); } }
                5 if index < v.matrices.len() && value != 0 => v.matrices[index] = std::slice::from_raw_parts(value as *const f32, count.min(64)).iter().map(|&x| finite(x)).collect(),
                6 if index < v.ports.len() => v.ports[index].volume = finite(f32::from_bits(value as u32)),
                7 if index < v.ports.len() => v.ports[index].matrix = value as u32 as i32,
                _ => unknown("command", id, 16),
            }
        }
        0
    }
    /// A voice's state, `size` bytes of it: flags 0, neither in use nor playing.
    fn sceNgs2VoiceGetState(voice: u64, state: *mut u8, size: u64) -> i32 {
        if tracing() { trace("VoiceGetState", size, std::ptr::null(), 0, format_args!("voice {voice:#x}, size {size}")); }
        if state.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        std::ptr::write_bytes(state, 0, size as usize);
        let mut m = MIX.lock();
        let Some(v) = m.voice(voice) else { return 0 };
        let mut st = [0u8; 56];
        st[..4].copy_from_slice(&v.state_flags().to_le_bytes());
        if v.kind == Kind::Sampler {
            st[8..12].copy_from_slice(&1.0f32.to_le_bytes());
            st[24..32].copy_from_slice(&v.decoded_samples.to_le_bytes());
            st[32..40].copy_from_slice(&v.decoded_bytes.to_le_bytes());
            st[40..48].copy_from_slice(&v.current_user.to_le_bytes());
            st[48..56].copy_from_slice(&v.waveform_data.to_le_bytes());
        }
        std::ptr::copy_nonoverlapping(st.as_ptr(), state, (size as usize).min(56));
        0
    }
    /// A voice's state flags, as its state says.
    fn sceNgs2VoiceGetStateFlags(voice: u64, flags: *mut u32) -> i32 {
        if flags.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        *flags = MIX.lock().voice(voice).map_or(0, |v| v.state_flags());
        0
    }
    /// The default options: 256-sample grains of at most 512, 48 kHz, voices of up to 8 channels.
    fn sceNgs2SystemResetOption(option: *mut u8) -> i32 {
        if option.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        std::ptr::write_bytes(option, 0, SYSTEM_OPTION_BYTES);
        (option as *mut u64).write_unaligned(SYSTEM_OPTION_BYTES as u64);
        let words = option.add(8 + 64 + 32 + 4) as *mut u32;
        for (k, v) in [512u32, 256, 48_000, 8].into_iter().enumerate() {
            words.add(k).write_unaligned(v);
        }
        0
    }
    /// (work, the speakers' angles or NULL for the usual ones, the unit of a turn, the speaker
    /// count; none and NULL: 7 speakers). The title's angles come in its channel order; they
    /// are kept as given, within one turn.
    fn sceNgs2PanInit(work: *mut PanWork, angles: *const f32, unit: f32, speakers: u32) -> i32 {
        if work.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        pan_init(&mut *work, (!angles.is_null()).then(|| std::slice::from_raw_parts(angles, speakers.min(8) as usize)), unit, speakers)
    }
    /// (work, {angle, distance, level, LFE level} per input channel, their count, output
    /// channels (1, 2, 6 or 8), the matrix out): checked, and all zero, as nothing is mixed.
    fn sceNgs2PanGetVolumeMatrix(work: *const PanWork, params: *const u8, num: u32, format: u32, out: *mut f32) -> i32 {
        if work.is_null() { return ERR_INVALID_PAN_WORK; }
        if params.is_null() { return ERR_INVALID_PAN_PARAM; }
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        static CALLS: AtomicU64 = AtomicU64::new(0);
        if CALLS.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::info!("ngs2: PanGetVolumeMatrix: {num} input(s), output format {format}, speakers {} (a zero matrix here: the panner is not implemented)", (*work).speakers);
        }
        let r = pan_check(&*work, num, format);
        if r == 0 {
            std::ptr::write_bytes(out, 0, (num * format) as usize);
        }
        r
    }
    /// An output port's connection: none.
    fn sceNgs2VoiceGetPortInfo(voice: u64, port: u32, info: *mut u8, size: u64) -> i32 {
        if tracing() { trace("VoiceGetPortInfo", port as u64, std::ptr::null(), 0, format_args!("voice {voice:#x}, port {port}, size {size}")); }
        if info.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        std::ptr::write_bytes(info, 0, size as usize);
        0
    }
    /// The part of a waveform's data that holds the samples asked for: the block is the title's
    /// 0x20 bytes. Not worked out (nothing is decoded): an empty block at the data's start.
    fn sceNgs2CalcWaveformBlock(format: *const u8, pos: u32, num: u32, block: *mut u8) -> i32 {
        if tracing() && !format.is_null() { trace("CalcWaveformBlock format", (format as *const u32).read_unaligned() as u64, format, 64, format_args!("pos {pos}, num {num} (the format's first 64 bytes; key = its first word)")); }
        if block.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        std::ptr::write_bytes(block, 0, 0x20);
        stub_log("sceNgs2CalcWaveformBlock (an empty block: NGS2 is silent here)", 0);
        0
    }
    fn sceNgs2ReportRegisterHandler(kind: u32, handler: u64, user: u64, out: *mut u64) -> i32 {
        if !out.is_null() { *out = 0x4E47_0000_0001 + kind as u64; }
        0
    }
    /// A system's grain in samples from now on (64..1024 here).
    fn sceNgs2SystemSetGrainSamples(system: u64, samples: u32) -> i32 {
        match MIX.lock().systems.get_mut(&system) {
            Some((_, g)) => { *g = samples.clamp(64, 1024) as usize; 0 }
            None => ERR_INVALID_SYSTEM_HANDLE,
        }
    }
    /// A system's output rate from now on.
    fn sceNgs2SystemSetSampleRate(system: u64, rate: u32) -> i32 {
        match MIX.lock().systems.get_mut(&system) {
            Some((m, _)) => { m.rate = rate.clamp(8_000, 192_000); 0 }
            None => ERR_INVALID_SYSTEM_HANDLE,
        }
    }
    /// Renders one grain: `infos` are {buffer, size in bytes, waveform type, channels}.
    fn sceNgs2SystemRender(system: u64, infos: *const u64, num: u32) -> i32 {
        if !OBJECTS.lock().is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        if infos.is_null() && num != 0 { return ERR_INVALID_BUFFER_INFO; }
        if tracing() { trace("SystemRender", num as u64, infos as *const u8, num as usize * 24, format_args!("system {system:#x}, num {num} (24 bytes per info)")); }
        let buffers: Vec<Buffer> = (0..num as usize).map(|i| {
            let w = *infos.add(i * 3 + 2);
            Buffer { at: *infos.add(i * 3) as usize, size: *infos.add(i * 3 + 1) as usize, ty: w as u32, channels: (w >> 32) as u32 }
        }).collect();
        let t = std::time::Instant::now();
        let mut m = MIX.lock();
        let Some((mx, grain)) = m.systems.get_mut(&system) else { return ERR_INVALID_SYSTEM_HANDLE };
        let grain = *grain;
        if mixing() {
            mx.render(grain, &buffers);
        } else {
            for b in &buffers {
                if b.at != 0 { std::ptr::write_bytes(b.at as *mut u8, 0, b.size); }
            }
        }
        PITCHED_UP.store(mx.pitched_up as u64, Ordering::Relaxed);
        LARGEST_STEP.store(mx.largest_step.to_bits() as u64, Ordering::Relaxed);
        for (k, kind) in [Kind::Sampler, Kind::Submixer, Kind::Mastering].into_iter().enumerate() {
            PLAYING[k].store(mx.voices.values().filter(|v| v.kind == kind && v.play == Play::Playing).count() as u64, Ordering::Relaxed);
        }
        drop(m);
        let ns = t.elapsed().as_nanos() as u64;
        GRAINS.fetch_add(1, Ordering::Relaxed);
        GRAIN_NS.fetch_add(ns, Ordering::Relaxed);
        GRAIN_MAX_NS.fetch_max(ns, Ordering::Relaxed);
        0
    }
}

fn pan_init(work: &mut PanWork, angles: Option<&[f32]>, unit: f32, speakers: u32) -> i32 {
    if angles.is_some() && !pan_unit(unit) {
        return ERR_INVALID_PAN_UNIT_ANGLE;
    }
    let speakers = if angles.is_none() && speakers == 0 { 7 } else { speakers };
    let Some(usual) = pan_layout(speakers) else { return ERR_INVALID_PAN_SPEAKER };
    let unit = if pan_unit(unit) { unit } else { 360.0 };
    *work = PanWork { angles: [0.0; 8], unit, speakers };
    for k in 0..speakers as usize {
        work.angles[k] = match angles {
            Some(a) => a[k].rem_euclid(unit),
            None => usual[k] * unit / 360.0,
        };
    }
    work.angles[speakers as usize] = work.angles[0] + unit;
    0
}

fn pan_check(work: &PanWork, num: u32, format: u32) -> i32 {
    if !matches!(format, 1 | 2 | 6 | 8) {
        return ERR_INVALID_PAN_MATRIX_FORMAT;
    }
    if pan_layout(work.speakers).is_none() {
        return ERR_INVALID_PAN_SPEAKER;
    }
    if !pan_unit(work.unit) {
        return ERR_INVALID_PAN_UNIT_ANGLE;
    }
    if num > 8 {
        return ERR_INVALID_NUM_CHANNELS;
    }
    0
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceNgs2", [
        sceNgs2SystemCreateWithAllocator, sceNgs2SystemDestroy, sceNgs2SystemRender, sceNgs2RackCreateWithAllocator,
        sceNgs2RackDestroy, sceNgs2RackGetVoiceHandle, sceNgs2VoiceControl, sceNgs2VoiceRunCommands, sceNgs2VoiceGetState,
        sceNgs2VoiceGetPortInfo, sceNgs2CalcWaveformBlock, sceNgs2ReportRegisterHandler,
        sceNgs2VoiceGetStateFlags, sceNgs2SystemResetOption, sceNgs2PanInit, sceNgs2PanGetVolumeMatrix,
        sceNgs2SystemSetGrainSamples, sceNgs2SystemSetSampleRate,
    ]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handles_name_their_objects_and_die_with_their_owner() {
        let mut g = Objects::new();
        let s = g.add(Obj::System);
        let (a, b) = (g.add(Obj::Rack(s)), g.add(Obj::Rack(s)));
        let v = g.voice(a, 3);
        assert_eq!(g.voice(a, 3), v);
        let w = g.voice(b, 3);
        assert!(v != w && v != g.voice(a, 4));
        assert!(g.is_system(s) && g.is_rack(a) && g.is_voice(v) && !g.is_rack(v) && !g.is_voice(0));
        g.remove_rack(a);
        assert!(!g.is_rack(a) && !g.is_voice(v) && g.is_voice(w));
        g.remove_system(s);
        assert!(g.map.is_empty());
        assert!(g.add(Obj::System) > w);
    }

    #[test]
    fn a_render_is_silence_in_every_buffer() {
        let (mut s, mut one, mut two) = (0u64, [0xffu8; 24], [0xffu8; 8]);
        unsafe {
            assert_eq!(sceNgs2SystemCreateWithAllocator(std::ptr::null(), std::ptr::null(), &mut s), 0);
            let infos = [one.as_mut_ptr() as u64, 16, 6 << 32, two.as_mut_ptr() as u64, 8, 6 << 32];
            assert_eq!(sceNgs2SystemRender(s, infos.as_ptr(), 2), 0);
            assert_eq!(sceNgs2SystemRender(s + 8, infos.as_ptr(), 2), ERR_INVALID_SYSTEM_HANDLE);
            assert_eq!(sceNgs2SystemDestroy(s, std::ptr::null_mut()), 0);
        }
        assert!(one[..16] == [0; 16] && one[16..] == [0xff; 8] && two == [0; 8]);
    }

    /// A param of the chain: {u16 size, s16 next, u32 id} and its payload words.
    fn param(id: u32, words: &[u32], last: bool) -> Vec<u8> {
        let size = 8 + 4 * words.len();
        let mut v = Vec::with_capacity(size);
        v.extend((size as u16).to_le_bytes());
        v.extend((if last { 0 } else { size as i16 }).to_le_bytes());
        v.extend(id.to_le_bytes());
        for w in words {
            v.extend(w.to_le_bytes());
        }
        v
    }

    fn lo(x: u64) -> u32 {
        x as u32
    }
    fn hi(x: u64) -> u32 {
        (x >> 32) as u32
    }

    /// Through the library's calls as a title makes them: a PCM16 sampler patched to a stereo
    /// mastering voice that writes render buffer 1 (f32); the samples come out, the state says
    /// playing and how many were decoded, and Empty once the block has played.
    #[test]
    fn a_pcm16_voice_sounds_through_the_calls_and_reports_its_state() {
        let pcm: Vec<i16> = (1..=1024).map(|k| (k * 30) as i16).collect();
        let (mut sys, mut sr, mut mr, mut sv, mut mv) = (0u64, 0u64, 0u64, 0u64, 0u64);
        unsafe {
            assert_eq!(sceNgs2SystemCreateWithAllocator(std::ptr::null(), std::ptr::null(), &mut sys), 0);
            // The test's samples are host memory, which the guest memory map does not know.
            MIX.lock().systems.get_mut(&sys).unwrap().0.readable = |_, _| true;
            assert_eq!(sceNgs2RackCreateWithAllocator(sys, 0x1000, std::ptr::null(), std::ptr::null(), &mut sr), 0);
            assert_eq!(sceNgs2RackCreateWithAllocator(sys, 0x3000, std::ptr::null(), std::ptr::null(), &mut mr), 0);
            assert_eq!(sceNgs2RackGetVoiceHandle(sr, 0, &mut sv), 0);
            assert_eq!(sceNgs2RackGetVoiceHandle(mr, 0, &mut mv), 0);
            let mut m = param(0x3000_0000, &[2, 0], false);
            m.extend(param(0x3000_0005, &[1, 0], false));
            m.extend(param(0x0000_0006, &[1], true));
            assert_eq!(sceNgs2VoiceControl(mv, m.as_ptr()), 0);
            // One block: offset 0, 2048 bytes, no repeats or skip, 512 frames (two grains), user data 9.
            let mut block = Vec::new();
            for w in [0u64, 2048] { block.extend(w.to_le_bytes()); }
            for w in [0u32, 0, 512, 0] { block.extend(w.to_le_bytes()); }
            block.extend(9u64.to_le_bytes());
            let (data, list) = (pcm.as_ptr() as u64, block.as_ptr() as u64);
            let mut c = param(0x1000_0000, &[0x12, 2, 48_000, 0, 0, 0, 0, 0], false);
            c.extend(param(0x1000_0001, &[lo(data), hi(data), 4, 1, lo(list), hi(list)], false));
            c.extend(param(0x0000_0005, &[0, 0, lo(mv), hi(mv)], false));
            c.extend(param(0x0000_0006, &[1], true));
            assert_eq!(sceNgs2VoiceControl(sv, c.as_ptr()), 0);
            let mut flags = 7u32;
            assert_eq!(sceNgs2VoiceGetStateFlags(sv, &mut flags), 0);
            assert_eq!(flags, 1, "PLAY reads as 1 until the render");
            let (mut a, mut b) = (vec![1.0f32; 6 * 256], vec![1.0f32; 2 * 256]);
            let infos = [a.as_mut_ptr() as u64, (a.len() * 4) as u64, 0x18 | 6 << 32, b.as_mut_ptr() as u64, (b.len() * 4) as u64, 0x18 | 2 << 32];
            assert_eq!(sceNgs2SystemRender(sys, infos.as_ptr(), 2), 0);
            assert!(a.iter().all(|&x| x == 0.0), "buffer 0: nobody writes it");
            assert_eq!(b[0], 30.0 / 32768.0, "left of the first frame");
            assert_eq!(b[1], 60.0 / 32768.0, "right of the first frame");
            assert_eq!(b[2 * 127 + 1], (256 * 30) as f32 / 32768.0, "right of frame 127");
            let mut st = [0u8; 56];
            assert_eq!(sceNgs2VoiceGetState(sv, st.as_mut_ptr(), 56), 0);
            assert_eq!(u32::from_le_bytes(st[..4].try_into().unwrap()), 3, "playing");
            assert!(u64::from_le_bytes(st[24..32].try_into().unwrap()) >= 256, "frames decoded");
            assert_eq!(u64::from_le_bytes(st[40..48].try_into().unwrap()), 9, "the block's user data");
            for _ in 0..3 { assert_eq!(sceNgs2SystemRender(sys, infos.as_ptr(), 2), 0); }
            assert_eq!(sceNgs2VoiceGetStateFlags(sv, &mut flags), 0);
            assert_eq!(flags, 0, "Empty once its block has played");
            assert_eq!(sceNgs2SystemDestroy(sys, std::ptr::null_mut()), 0);
        }
    }

    #[test]
    fn guest_ranges_not_mapped_are_not_readable() {
        assert!(!guest_readable(0x10, 4), "below 64 KiB");
        assert!(!guest_readable(usize::MAX - 2, 8), "past the end of the address space");
        assert!(!guest_readable(0x7f1_0000_0000, 4096), "nothing mapped there");
    }

    #[test]
    fn the_panner_lays_out_its_speakers_and_checks_the_matrix() {
        let mut w = PanWork { angles: [0.0; 8], unit: 0.0, speakers: 0 };
        assert_eq!(pan_init(&mut w, None, 0.0, 0), 0);
        assert_eq!((w.speakers, w.unit, w.angles[1], w.angles[7]), (7, 360.0, 40.0, 360.0), "7 by default, the first again after the last");
        assert_eq!(pan_init(&mut w, None, std::f32::consts::TAU, 2), 0);
        assert!((w.angles[0] - std::f32::consts::FRAC_PI_2).abs() < 1e-6, "the usual angles in the unit asked");
        assert_eq!(pan_init(&mut w, Some(&[-30.0, 30.0]), 360.0, 2), 0);
        assert_eq!(w.angles[..3], [330.0, 30.0, 690.0], "within one turn");
        assert_eq!(pan_init(&mut w, Some(&[0.0; 3]), 360.0, 3), ERR_INVALID_PAN_SPEAKER);
        assert_eq!(pan_init(&mut w, Some(&[0.0; 2]), 100.0, 2), ERR_INVALID_PAN_UNIT_ANGLE);
        assert_eq!(pan_check(&w, 2, 3), ERR_INVALID_PAN_MATRIX_FORMAT);
        assert_eq!(pan_check(&w, 9, 2), ERR_INVALID_NUM_CHANNELS);
        assert_eq!(pan_check(&w, 2, 8), 0);
    }

    #[test]
    fn default_options_are_written_where_titles_read_them() {
        let mut o = [0xFFu8; SYSTEM_OPTION_BYTES + 4];
        unsafe { assert_eq!(sceNgs2SystemResetOption(o.as_mut_ptr()), 0) };
        assert_eq!(u64::from_le_bytes(o[..8].try_into().unwrap()), 144);
        let at = |k: usize| u32::from_le_bytes(o[108 + 4 * k..112 + 4 * k].try_into().unwrap());
        assert_eq!((at(0), at(1), at(2), at(3)), (512, 256, 48_000, 8));
        assert_eq!(o[104..108], [0; 4], "no flags");
        assert_eq!(o[SYSTEM_OPTION_BYTES], 0xFF, "144 bytes, no more");
    }
}
