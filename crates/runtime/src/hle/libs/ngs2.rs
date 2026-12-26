//! libSceNgs2, the console's software synthesizer, silent: systems, racks and voices exist and
//! take their commands, every voice reads as stopped, and a render writes silence. A title that
//! plays its music and effects through NGS2 runs, without that sound.
//! (The samplers, filters and reverbs, and custom racks' own modules, are not implemented.)

use crate::hle::{Registry, stub_log};
use crate::{reg, sysv};
use parking_lot::Mutex;
use std::collections::BTreeMap;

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
        if tracing() { trace("SystemCreate option", 0, option, if option.is_null() { 0 } else { SYSTEM_OPTION_BYTES }, format_args!("allocator {allocator:p}, handle {:#x}", *out)); }
        stub_log("sceNgs2SystemCreateWithAllocator (NGS2 is silent here: no synthesis)", 0);
        0
    }
    fn sceNgs2SystemDestroy(system: u64, out: *mut u8) -> i32 {
        let mut g = OBJECTS.lock();
        if !g.is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        g.remove_system(system);
        0
    }
    fn sceNgs2RackCreateWithAllocator(system: u64, id: u32, option: *const u8, allocator: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let mut g = OBJECTS.lock();
        if !g.is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        *out = g.add(Obj::Rack(system));
        let h = *out;
        drop(g);
        if tracing() { trace("RackCreate", id as u64, option, if option.is_null() { 0 } else { 128 }, format_args!("system {system:#x}, rack id {id:#x}, handle {h:#x} (option's first 128 bytes)")); }
        0
    }
    fn sceNgs2RackDestroy(rack: u64, out: *mut u8) -> i32 {
        let mut g = OBJECTS.lock();
        if !g.is_rack(rack) { return ERR_INVALID_RACK_HANDLE; }
        g.remove_rack(rack);
        0
    }
    fn sceNgs2RackGetVoiceHandle(rack: u64, index: u32, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        let mut g = OBJECTS.lock();
        if !g.is_rack(rack) { return ERR_INVALID_RACK_HANDLE; }
        *out = g.voice(rack, index);
        0
    }
    fn sceNgs2VoiceControl(voice: u64, params: *const u8) -> i32 {
        if tracing() && !params.is_null() { trace_params(voice, params); }
        if OBJECTS.lock().is_voice(voice) { 0 } else { ERR_INVALID_VOICE_HANDLE }
    }
    fn sceNgs2VoiceRunCommands(voice: u64, commands: *const u8, num: u32) -> i32 {
        if tracing() && !commands.is_null() { trace("VoiceRunCommands", (commands as *const u32).read_unaligned() as u64, commands, (num as usize).clamp(1, 8) * 32, format_args!("voice {voice:#x}, num {num} (32 bytes per command shown, at most 8; key = the first word)")); }
        if OBJECTS.lock().is_voice(voice) { 0 } else { ERR_INVALID_VOICE_HANDLE }
    }
    /// A voice's state, `size` bytes of it: flags 0, neither in use nor playing.
    fn sceNgs2VoiceGetState(voice: u64, state: *mut u8, size: u64) -> i32 {
        if tracing() { trace("VoiceGetState", size, std::ptr::null(), 0, format_args!("voice {voice:#x}, size {size}")); }
        if state.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        std::ptr::write_bytes(state, 0, size as usize);
        0
    }
    /// A voice's state flags: none (stopped, as every voice here).
    fn sceNgs2VoiceGetStateFlags(voice: u64, flags: *mut u32) -> i32 {
        if flags.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        *flags = 0;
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
    /// Renders one grain: `infos` are {buffer, size in bytes, waveform type, channels}.
    fn sceNgs2SystemRender(system: u64, infos: *const u64, num: u32) -> i32 {
        if !OBJECTS.lock().is_system(system) { return ERR_INVALID_SYSTEM_HANDLE; }
        if infos.is_null() && num != 0 { return ERR_INVALID_BUFFER_INFO; }
        if tracing() { trace("SystemRender", num as u64, infos as *const u8, num as usize * 24, format_args!("system {system:#x}, num {num} (24 bytes per info)")); }
        for i in 0..num as usize {
            let (buffer, size) = (*infos.add(i * 3) as *mut u8, *infos.add(i * 3 + 1) as usize);
            if !buffer.is_null() { std::ptr::write_bytes(buffer, 0, size); }
        }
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
