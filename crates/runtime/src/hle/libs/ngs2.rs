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

sysv! {
    fn sceNgs2SystemCreateWithAllocator(option: *const u8, allocator: *const u8, out: *mut u64) -> i32 {
        if out.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        *out = OBJECTS.lock().add(Obj::System);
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
        if OBJECTS.lock().is_voice(voice) { 0 } else { ERR_INVALID_VOICE_HANDLE }
    }
    fn sceNgs2VoiceRunCommands(voice: u64, commands: *const u8, num: u32) -> i32 {
        if OBJECTS.lock().is_voice(voice) { 0 } else { ERR_INVALID_VOICE_HANDLE }
    }
    /// A voice's state, `size` bytes of it: flags 0, neither in use nor playing.
    fn sceNgs2VoiceGetState(voice: u64, state: *mut u8, size: u64) -> i32 {
        if state.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        std::ptr::write_bytes(state, 0, size as usize);
        0
    }
    /// An output port's connection: none.
    fn sceNgs2VoiceGetPortInfo(voice: u64, port: u32, info: *mut u8, size: u64) -> i32 {
        if info.is_null() { return ERR_INVALID_OUT_ADDRESS; }
        if !OBJECTS.lock().is_voice(voice) { return ERR_INVALID_VOICE_HANDLE; }
        std::ptr::write_bytes(info, 0, size as usize);
        0
    }
    /// The part of a waveform's data that holds the samples asked for: the block is the title's
    /// 0x20 bytes. Not worked out (nothing is decoded): an empty block at the data's start.
    fn sceNgs2CalcWaveformBlock(format: *const u8, pos: u32, num: u32, block: *mut u8) -> i32 {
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
        for i in 0..num as usize {
            let (buffer, size) = (*infos.add(i * 3) as *mut u8, *infos.add(i * 3 + 1) as usize);
            if !buffer.is_null() { std::ptr::write_bytes(buffer, 0, size); }
        }
        0
    }
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceNgs2", [
        sceNgs2SystemCreateWithAllocator, sceNgs2SystemDestroy, sceNgs2SystemRender, sceNgs2RackCreateWithAllocator,
        sceNgs2RackDestroy, sceNgs2RackGetVoiceHandle, sceNgs2VoiceControl, sceNgs2VoiceRunCommands, sceNgs2VoiceGetState,
        sceNgs2VoiceGetPortInfo, sceNgs2CalcWaveformBlock, sceNgs2ReportRegisterHandler,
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
}
