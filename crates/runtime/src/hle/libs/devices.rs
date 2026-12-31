//! Audio output (AudioOut), game pad (see `crate::input`), mouse, mic, voice.
//!
//! AudioOut currently paces output in real time without producing sound (the
//! host audio backend comes later); this keeps FMOD's mixer timing correct.

use crate::hle::Registry;
use crate::{fixed, reg, sysv};
use parking_lot::Mutex;
use std::time::{Duration, Instant};

// ---------------------------------------------------------------------------
// AudioOut

#[derive(Clone)]
struct Port {
    kind: i32,
    len: u32,
    freq: u32,
    format: u32,
    next: Instant,
    volume: [i32; 8],
    /// Host mixer stream (`crate::audio`).
    stream: usize,
}

/// Port types routed to the speakers (main, BGM, voice); the pad speaker and
/// personal (headphone) ports are not routed yet.
fn routed(kind: i32) -> bool {
    matches!(kind, 0 | 1 | 2)
}

/// Converts one output buffer to stereo f32 at 48 kHz: S16 or float, mono,
/// stereo or 8 channels (L R C LFE + surround pairs, downmixed at -3 dB),
/// scaled by the port volume (32768 = 0 dB).
unsafe fn to_stereo(p: &Port, ptr: *const u8) -> Vec<f32> {
    let frames = p.len as usize;
    let ch = port_channels(p.format) as usize;
    let float = matches!(p.format & 0xFF, 3 | 4 | 5 | 7);
    let sample = |i: usize| -> f32 {
        if float {
            unsafe { *(::platform::guestspace::host(ptr as u64) as *const f32).add(i) }
        } else {
            (unsafe { *(::platform::guestspace::host(ptr as u64) as *const i16).add(i) }) as f32 / 32768.0
        }
    };
    let vol = |c: usize| p.volume[c.min(7)] as f32 / 32768.0;
    let mut out = Vec::with_capacity(2 * frames);
    const K: f32 = 0.7071;
    for f in 0..frames {
        let b = f * ch;
        let (l, r) = match ch {
            1 => {
                let m = sample(b) * vol(0);
                (m, m)
            }
            2 => (sample(b) * vol(0), sample(b + 1) * vol(1)),
            _ => {
                let c = sample(b + 2) * vol(2) * K;
                let l = sample(b) * vol(0) + c + K * (sample(b + 4) * vol(4) + sample(b + 6) * vol(6));
                let r = sample(b + 1) * vol(1) + c + K * (sample(b + 5) * vol(5) + sample(b + 7) * vol(7));
                (l, r)
            }
        };
        out.push(l);
        out.push(r);
    }
    out
}

static PORTS: Mutex<Vec<Option<Port>>> = Mutex::new(Vec::new());

guest! {
/// RAD's speaker-gain setter (`titlefix` "stereo movie sound on both front speakers",
/// eboot+0x1e4b340; rdi the voice (its channel count at +0x38), rsi a speaker-by-channel gain
/// matrix (speaker s, channel c at 2s + c for a stereo voice), edx the speaker count). The
/// title's movie player routes track k to speaker k alone, which for a stereo track is the
/// left channel at the front left and the right nowhere: the right channel then goes to the
/// front right with the left's gain. The first calls are logged.
pub extern "sysv64" fn rad_speaker_hook(regs: *const u64, _arg: u32) {
    let r = |i: usize| unsafe { *regs.add(i) };
    let (voice, matrix, count) = (r(7), r(6), r(2) as u32);
    if voice == 0 || matrix == 0 {
        return;
    }
    let ch = unsafe { std::ptr::read_unaligned(::platform::guestspace::host(((voice + 0x38)) as u64) as *const u32) };
    let n = (count.min(8) * ch.clamp(1, 8)) as usize;
    let at = |i: usize| ::platform::guestspace::host(((matrix + 4 * i as u64)) as u64) as *mut f32;
    let mut fixed = false;
    if ch == 2 && count >= 2 {
        let g0 = unsafe { std::ptr::read_unaligned(at(0)) };
        let rest_silent = (1..n).all(|i| unsafe { std::ptr::read_unaligned(at(i)) } == 0.0);
        if g0 != 0.0 && rest_silent {
            unsafe { std::ptr::write_unaligned(at(3), g0) };
            fixed = true;
        }
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 8 {
        let gains: Vec<String> = (0..n.min(16)).map(|i| format!("{:.2}", unsafe { std::ptr::read_unaligned(at(i)) })).collect();
        crate::info!(
            "RAD speaker gains: voice {voice:#x} ({ch} channels), {count} speakers, matrix [{}]{} (from {})",
            gains.join(" "),
            if fixed { ": the right channel added to the front right" } else { "" },
            crate::platform::loader_hooks::current_guest_frames(3).join(" <- ")
        );
    }
}
}

/// A raw capture of the AudioOut ports (`start_raw_capture`): per port its
/// channels and samples, and the frames each port still takes.
struct RawCapture {
    dir: std::path::PathBuf,
    n: u32,
    frames: usize,
    ports: std::collections::BTreeMap<i32, (usize, Vec<f32>)>,
}

static RAW: Mutex<Option<RawCapture>> = Mutex::new(None);

/// `audio ports <seconds>` (control): the next seconds of every AudioOut
/// port's buffers as the title wrote them (all channels, as float, before
/// the port volume and the stereo fold) to `<run dir>/audioout-<port>-<n>.wav`.
pub fn start_raw_capture(seconds: f64) -> Result<(), String> {
    let dir = crate::run_dir().ok_or("no run directory")?;
    let mut g = RAW.lock();
    if g.is_some() {
        return Err("an AudioOut port capture is in progress".into());
    }
    static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    *g = Some(RawCapture { dir: dir.to_path_buf(), n: N.fetch_add(1, std::sync::atomic::Ordering::Relaxed), frames: (seconds * 48000.0) as usize, ports: Default::default() });
    crate::info!("AudioOut: capturing {seconds} s of each port's buffers");
    Ok(())
}

/// Adds one output buffer of port `h` to the raw capture in progress.
unsafe fn raw_add(h: i32, p: &Port, ptr: *const u8) {
    let mut g = RAW.lock();
    let Some(rc) = g.as_mut() else { return };
    let ch = port_channels(p.format) as usize;
    let float = matches!(p.format & 0xFF, 3 | 4 | 5 | 7);
    let e = rc.ports.entry(h).or_insert_with(|| (ch, Vec::new()));
    for i in 0..p.len as usize * ch {
        e.1.push(if float { unsafe { *(::platform::guestspace::host(ptr as u64) as *const f32).add(i) } } else { (unsafe { *(::platform::guestspace::host(ptr as u64) as *const i16).add(i) }) as f32 / 32768.0 });
    }
    if rc.ports.values().all(|(c, v)| v.len() / c < rc.frames) {
        return;
    }
    let rc = g.take().unwrap();
    drop(g);
    let _ = std::thread::Builder::new().name("audioout-capture".into()).spawn(move || {
        for (port, (ch, v)) in &rc.ports {
            let path = rc.dir.join(format!("audioout-{port}-{}.wav", rc.n));
            let data = 4 * v.len() as u32;
            let mut b = Vec::with_capacity(46 + data as usize);
            b.extend_from_slice(b"RIFF");
            b.extend_from_slice(&(38 + data).to_le_bytes());
            b.extend_from_slice(b"WAVEfmt ");
            b.extend_from_slice(&18u32.to_le_bytes());
            b.extend_from_slice(&3u16.to_le_bytes());
            b.extend_from_slice(&(*ch as u16).to_le_bytes());
            b.extend_from_slice(&48000u32.to_le_bytes());
            b.extend_from_slice(&(48000 * 4 * *ch as u32).to_le_bytes());
            b.extend_from_slice(&(4 * *ch as u16).to_le_bytes());
            b.extend_from_slice(&32u16.to_le_bytes());
            b.extend_from_slice(&0u16.to_le_bytes());
            b.extend_from_slice(b"data");
            b.extend_from_slice(&data.to_le_bytes());
            for s in v {
                b.extend_from_slice(&s.to_le_bytes());
            }
            match std::fs::write(&path, &b) {
                Ok(()) => crate::info!("AudioOut: port {port} capture written: {} ({} channels, {:.1} s)", path.display(), ch, v.len() as f64 / *ch as f64 / 48000.0),
                Err(e) => crate::warn!("AudioOut: port {port} capture {}: {e}", path.display()),
            }
        }
    });
}

fn port_channels(format: u32) -> u32 {
    match format & 0xFF {
        0 | 3 => 1,
        1 | 4 => 2,
        _ => 8,
    }
}

// ---------------------------------------------------------------------------
// Pad

#[repr(C)]
#[derive(Clone, Copy)]
struct PadData {
    buttons: u32,
    lx: u8,
    ly: u8,
    rx: u8,
    ry: u8,
    l2: u8,
    r2: u8,
    pad0: [u8; 2],
    orientation: [f32; 4],
    acceleration: [f32; 3],
    angular_velocity: [f32; 3],
    touch: [u8; 24],
    connected: u8,
    pad1: [u8; 3],
    timestamp: u64,
    ext: [u8; 16],
    connected_count: u8,
    reserve: [u8; 2],
    unique_len: u8,
    unique: [u8; 12],
}

/// Logs the title's pad buffers and their readers (the first eight buffer
/// and call site pairs).
fn note_pad_buffer(data: *mut PadData, how: &str) {
    static SEEN: parking_lot::Mutex<Vec<(u64, String)>> = parking_lot::Mutex::new(Vec::new());
    // Every read at first, then every 64th (the guest unwind costs ~20 us).
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if (n >= 256 && n % 64 != 0) || SEEN.lock().len() >= 8 {
        return;
    }
    let frames = crate::platform::loader_hooks::current_guest_frames(4);
    let key = (data as u64, frames.first().cloned().unwrap_or_default());
    let mut g = SEEN.lock();
    if g.len() < 8 && !g.contains(&key) {
        g.push(key);
        drop(g);
        crate::info!("pad: {how} into {:#x} [{}] from {}", data as u64, crate::log::thread_name(), frames.join(" <- "));
    }
}

/// The touch data of a touch pad click (ScePadTouchData: touchNum, 3 reserved bytes, a reserved
/// word, then two ScePadTouch of x: u16, y: u16, id: u8 and 3 reserved bytes): a finger in the
/// middle of the half the click is on (`input::TOUCH_LEFT` / `TOUCH_RIGHT`; the touch surface is
/// `input::TOUCH_SIZE`, each half 960 wide), both halves two fingers, each contact's id new with each press
/// as the DualSense numbers them (0-127, wrapping). The game tells a click's half by the finger's
/// place: with no finger reported the click did nothing (the Tool Belt, a Discord report on 0.1.7,
/// 2026-11-25). With no click, `finger` (contact number, x, y): one drawn across the pad
/// (`input::swipe`).
#[derive(Default)]
struct TouchContacts {
    previous: [Option<(u32, u8)>; 2],
    next: u8,
}

impl TouchContacts {
    fn encode(&mut self, buttons: u32, mut fingers: [Option<(u32, u16, u16)>; 2]) -> [u8; 24] {
        use crate::input::{BTN_TOUCHPAD, TOUCH_LEFT, TOUCH_RIGHT, TOUCH_SIDES, TOUCH_SIZE};
        // A click without actual fingers retains the established half-pad contacts.
        if fingers.iter().all(Option::is_none) && buttons & BTN_TOUCHPAD != 0 {
            let sides = match buttons & TOUCH_SIDES { 0 => TOUCH_LEFT, s => s };
            fingers = [TOUCH_LEFT, TOUCH_RIGHT].map(|side| {
                (sides & side != 0).then_some((side, if side == TOUCH_LEFT { 480 } else { 1440 }, TOUCH_SIZE.1 / 2))
            });
        }
        let mut reserved = [false; 128];
        for &(source, id) in self.previous.iter().flatten() {
            if fingers.iter().flatten().any(|f| f.0 == source) { reserved[id as usize] = true; }
        }
        let mut next = [None; 2];
        let mut t = [0u8; 24];
        for (n, (source, x, y)) in fingers.into_iter().flatten().enumerate() {
            let id = self.previous.iter().flatten().find(|p| p.0 == source).map(|p| p.1).unwrap_or_else(|| {
                while reserved[(self.next & 0x7f) as usize] { self.next = self.next.wrapping_add(1); }
                let id = self.next & 0x7f;
                self.next = self.next.wrapping_add(1);
                reserved[id as usize] = true;
                id
            });
            next[n] = Some((source, id));
            let o = 8 + n * 8;
            t[o..o + 2].copy_from_slice(&x.min(TOUCH_SIZE.0 - 1).to_le_bytes());
            t[o + 2..o + 4].copy_from_slice(&y.min(TOUCH_SIZE.1 - 1).to_le_bytes());
            t[o + 4] = id;
            t[0] += 1;
        }
        self.previous = next;
        t
    }
}

fn touch_of(buttons: u32, fingers: [Option<(u32, u16, u16)>; 2]) -> [u8; 24] {
    static CONTACTS: parking_lot::Mutex<TouchContacts> = parking_lot::Mutex::new(TouchContacts { previous: [None; 2], next: 0 });
    CONTACTS.lock().encode(buttons, fingers)
}

fn read_pad() -> PadData {
    let mut d: PadData = unsafe { std::mem::zeroed() };
    let st = crate::input::pad_state();
    d.buttons = st.buttons & !(crate::input::TOUCH_SIDES | crate::input::SHAKE);
    d.touch = touch_of(st.buttons, crate::input::fingers());
    d.lx = st.lx;
    d.ly = st.ly;
    d.rx = st.rx;
    d.ry = st.ry;
    d.l2 = st.l2;
    d.r2 = st.r2;
    d.orientation = [0.0, 0.0, 0.0, 1.0];
    d.timestamp = crate::hle::kernel::time::guest_time_us();
    (d.acceleration, d.angular_velocity) = motion_of(st.buttons & crate::input::SHAKE != 0, d.timestamp);
    d.connected = 1;
    d.connected_count = 1;
    d
}

/// The motion sensors' acceleration (in g, as the pad reports it) and angular velocity (radians a
/// second) at `t_us`: resting flat (1 g up, still), or shaken (`input::SHAKE`): a side to side
/// swing of 2.5 g at 6 Hz with the matching twist, as a hand shakes a DualSense.
fn motion_of(shake: bool, t_us: u64) -> ([f32; 3], [f32; 3]) {
    if !shake {
        return ([0.0, 1.0, 0.0], [0.0; 3]);
    }
    let s = (t_us as f64 * 1e-6 * 6.0 * std::f64::consts::TAU).sin() as f32;
    ([2.5 * s, 1.0, 0.0], [0.0, 0.0, 6.0 * s])
}

sysv! {
    fn sceAudioOutInit() -> i32 { 0 }
    fn sceAudioOutOpen(user: i32, kind: i32, index: i32, len: u32, freq: u32, param: u32) -> i32 {
        if len == 0 || len % 256 != 0 || freq != 48000 { return 0x8026_0008u32 as i32; }
        let mut ports = PORTS.lock();
        let p = Port { kind, len, freq, format: param, next: Instant::now(), volume: [32768; 8], stream: crate::audio::new_stream() };
        let idx = match ports.iter().position(|p| p.is_none()) { Some(i) => { ports[i] = Some(p); i } None => { ports.push(Some(p)); ports.len() - 1 } };
        crate::info!("AudioOut v1 queue: {} grains, {:.1} ms", crate::audio::legacy_queue_depth(len as usize), crate::audio::legacy_queue_depth(len as usize) as f64 * len as f64 * 1000.0 / freq as f64);
        crate::info!("sceAudioOutOpen type {kind} len {len} freq {freq} format {:#x} ({} ch) -> port {}", param, port_channels(param), idx + 1);
        idx as i32 + 1
    }
    fn sceAudioOutClose(h: i32) -> i32 {
        let mut ports = PORTS.lock();
        match ports.get_mut((h - 1) as usize) { Some(p @ Some(_)) => { *p = None; 0 } _ => 0x8026_0004u32 as i32 }
    }
    /// Routed ports feed the host mixer (blocking while the output-sized queue is full,
    /// which paces the caller by the output clock); others are paced sinks.
    fn sceAudioOutOutput(h: i32, ptr: *const u8) -> i32 {
        let (port, wait) = {
            let mut ports = PORTS.lock();
            let Some(Some(p)) = ports.get_mut((h - 1) as usize) else { return 0x8026_0004u32 as i32 };
            let dur = Duration::from_secs_f64(p.len as f64 / p.freq as f64);
            let now = Instant::now();
            let start = if p.next > now { p.next } else { now };
            p.next = start + dur;
            (p.clone(), start.saturating_duration_since(now))
        };
        if !ptr.is_null() {
            raw_add(h, &port, ptr);
        }
        // (`DS_GUEST_CLOCK_DIV`: the buffer takes n times its length; nothing otherwise.)
        crate::hle::kernel::time::pace_audio(0x100 + h as u64, Duration::from_secs_f64(port.len as f64 / port.freq as f64));
        if routed(port.kind) {
            if !ptr.is_null() {
                crate::audio::push_stream(port.stream, to_stereo(&port, ptr), crate::audio::legacy_queue_depth(port.len as usize));
            }
            return 0;
        }
        if !wait.is_zero() { std::thread::sleep(wait); }
        0
    }
    fn sceAudioOutSetVolume(h: i32, flags: u32, vol: *const i32) -> i32 {
        let mut ports = PORTS.lock();
        let Some(Some(p)) = ports.get_mut((h - 1) as usize) else { return 0x8026_0004u32 as i32 };
        for i in 0..8 { if flags & (1 << i) != 0 && !vol.is_null() { p.volume[i] = *vol.add(i); } }
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if N.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 16 {
            crate::info!("sceAudioOutSetVolume port {h} flags {flags:#x}: volumes now {:?}", p.volume);
        }
        0
    }
    fn sceAudioOutGetPortState(h: i32, st: *mut u8) -> i32 {
        let ports = PORTS.lock();
        let Some(Some(p)) = ports.get((h - 1) as usize) else { return 0x8026_0004u32 as i32 };
        std::ptr::write_bytes(st, 0, 32);
        *(::platform::guestspace::host(st as u64) as *mut u16) = 1; // connected primary
        *st.add(2) = port_channels(p.format).min(8) as u8;
        *(st.add(4) as *mut i16) = 127;
        0
    }

    // ---- Pad
    fn scePadOpen(user: i32, kind: i32, index: i32, param: *const u8) -> i32 {
        if user != super::app::USER_ID { return 0x80920005u32 as i32; }
        crate::info!("scePadOpen user {user} type {kind} index {index} -> 1 (a controller {}; keyboard via window)", if crate::input::xinput_state().is_some() { "connected" } else { "not connected yet" });
        1
    }
    /// Special controllers (wheels, sticks): the console gives a handle, or this error where none is
    /// connected, as here always.
    fn scePadOpenExt(user: i32, kind: i32, index: i32, param: *const u8) -> i32 {
        static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
            crate::info!("scePadOpenExt user {user} type {kind} index {index}: no special controller connected");
        }
        0x80920007u32 as i32 // DEVICE_NOT_CONNECTED
    }
    fn scePadGetExtControllerInformation(h: i32, info: *mut u8) -> i32 {
        0x80920003u32 as i32 // INVALID_HANDLE: OpenExt never gives one
    }
    fn scePadReadState(h: i32, data: *mut PadData) -> i32 {
        if h != 1 || data.is_null() { return 0x80920003u32 as i32; }
        note_pad_buffer(data, "scePadReadState");
        std::ptr::write_unaligned(data, read_pad());
        0
    }
    /// Buffered read: this runtime samples the current state, so one entry is
    /// returned per call (ScePadData is 120 bytes, as the title's buffer confirms).
    fn scePadRead(h: i32, data: *mut PadData, num: i32) -> i32 {
        if h != 1 || data.is_null() || num < 1 { return 0x80920003u32 as i32; }
        note_pad_buffer(data, "scePadRead");
        std::ptr::write_unaligned(data, read_pad());
        1
    }
    fn scePadGetHandle(user: i32, kind: i32, index: i32) -> i32 {
        if user != super::app::USER_ID { return 0x80920005u32 as i32; }
        1
    }
    /// The light bar's colour (ScePadLightBarParam: red, green, blue): a PlayStation controller's
    /// light bar (`pspad`); XInput controllers have none. Adaptive triggers and motion sensors:
    /// accepted, not mapped (logged once).
    fn scePadSetLightBar(h: i32, color: *const u8) -> i32 {
        if !color.is_null() && !crate::input::SYSTEM_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            crate::pspad::set_lightbar(Some([*color, *color.add(1), *color.add(2)]));
        }
        0
    }
    fn scePadSetTriggerEffect(h: i32, param: *const u8) -> i32 { crate::hle::stub_log("scePadSetTriggerEffect (no adaptive triggers on the host pad)", 0); 0 }
    /// No adaptive triggers on the host pad, so no effect is ever running. The state's layout is
    /// not public; it is left as the caller set it (what the lenient import did, without harm).
    /// Both triggers' effect state: none running (0 for L2 and R2), written so callers do not
    /// read what they left there.
    fn scePadGetTriggerEffectState(h: i32, state: *mut u8) -> i32 {
        crate::hle::stub_log("scePadGetTriggerEffectState (no adaptive triggers on the host pad: none running)", 0);
        if state.is_null() { return 0x8092_0001u32 as i32; }
        std::ptr::write_bytes(state, 0, 8);
        0
    }
    fn scePadSetMotionSensorState(h: i32, enable: i32) -> i32 { crate::hle::stub_log("scePadSetMotionSensorState (no motion sensors mapped)", 0); 0 }
    fn scePadGetControllerInformation(h: i32, info: *mut u8) -> i32 {
        if info.is_null() { return 0x80920001u32 as i32; }
        std::ptr::write_bytes(info, 0, 28);
        *(::platform::guestspace::host(info as u64) as *mut f32) = 44.86;
        *(info.add(4) as *mut u16) = crate::input::TOUCH_SIZE.0;
        *(info.add(6) as *mut u16) = crate::input::TOUCH_SIZE.1;
        *info.add(8) = 13;
        *info.add(9) = 13;
        *info.add(10) = 0; // local connection
        *info.add(11) = 1; // connected count
        *info.add(12) = 1; // connected
        0
    }
    /// The controller's device class and its class data: a standard controller (class 0), which
    /// has no class data. {i32 class, u8 reserved[4], class data} — the class and reserved bytes
    /// are written; a standard controller's class data is not read.
    fn scePadDeviceClassGetExtendedInformation(h: i32, info: *mut u8) -> i32 {
        if h != 1 { return 0x80920003u32 as i32; }
        if info.is_null() { return 0x80920001u32 as i32; }
        std::ptr::write_bytes(info, 0, 8);
        0
    }
    /// A special device class's data (wheel, guitar, ...) parsed from a pad read. A standard
    /// controller has none: an error (invalid argument), and the caller reads the standard pad
    /// data, as Unity does on a non-zero result.
    fn scePadDeviceClassParseData(h: i32, data: *const u8, out: *mut u8) -> i32 {
        if h != 1 { return 0x80920003u32 as i32; }
        0x80920001u32 as i32
    }
    /// The light bar back to the system's own colour for the user.
    fn scePadResetLightBar(h: i32) -> i32 {
        if h != 1 { return 0x80920003u32 as i32; }
        crate::pspad::set_lightbar(None);
        0
    }
    /// The vibration mode (compatible or advanced haptics): accepted; rumble stays as it is.
    fn scePadSetVibrationMode(h: i32, mode: i32) -> i32 {
        if h != 1 { return 0x80920003u32 as i32; }
        0
    }
    /// Whether the controller is a Remote Play one: no.
    fn scePadIsRemoteController(h: i32, remote: *mut bool) -> i32 {
        if h != 1 { return 0x80920003u32 as i32; }
        if remote.is_null() { return 0x80920001u32 as i32; }
        *remote = false;
        0
    }
    fn scePadSetVibration(h: i32, param: *const u8) -> i32 {
        // (The shader preparation's self-play leaves the player's controller alone.)
        // (Every controller: the XInput ones and the PlayStation ones, `input::rumble`.)
        if !param.is_null() && !crate::input::SYSTEM_OFF.load(std::sync::atomic::Ordering::Relaxed) {
            crate::input::rumble((*param as u16) * 257, (*param.add(1) as u16) * 257);
        }
        0
    }
}

fixed! {
    scePadInit => 0,
    scePadClose => 0,
    scePadResetOrientation => 0,
    scePadSetAngularVelocityDeadbandState => 0,
    scePadSetTiltCorrectionState => 0,
    sceMouseInit => 0,
    sceMouseOpen => 0x80DF_0003u32,
    sceMouseClose => 0x80DF_0003u32,
    sceMouseRead => 0x80DF_0003u32,
    sceAudioInOpen => 0x8026_0007u32,
    sceAudioInClose => 0x8026_0007u32,
    sceAudioInInput => 0x8026_0007u32,
    sceVoiceInit => 0,
    sceVoiceInitHQ => 0,
    sceVoiceEnd => 0,
    sceVoiceStart => 0,
    sceVoiceStop => 0,
    sceVoiceCreatePort => 0x8082_0001u32,
    sceVoiceDeletePort => 0x8082_0001u32,
    sceVoiceConnectIPortToOPort => 0x8082_0001u32,
    sceVoiceDisconnectIPortFromOPort => 0x8082_0001u32,
    sceVoiceGetPortInfo => 0x8082_0001u32,
    sceVoiceReadFromOPort => 0x8082_0001u32,
    sceVoiceWriteToIPort => 0x8082_0001u32,
    sceVoiceGetPortAttr => 0x8082_0001u32,
    sceVoiceSetVolume => 0x8082_0001u32,
    // (Unnamed; NBA 2K27 calls it for a port.)
    ds_voice_port_call => 0x8082_0001u32,
}

pub fn register(r: &mut Registry) {
    reg!(r, "libSceAudioOut", [
        sceAudioOutInit, sceAudioOutOpen, sceAudioOutClose, sceAudioOutOutput, sceAudioOutSetVolume, sceAudioOutGetPortState,
    ]);
    reg!(r, "libScePad", [
        scePadInit, scePadOpen, scePadOpenExt, scePadGetExtControllerInformation, scePadClose, scePadReadState, scePadGetControllerInformation, scePadSetVibration,
        scePadRead, scePadGetHandle, scePadSetLightBar, scePadSetTriggerEffect, scePadGetTriggerEffectState, scePadSetMotionSensorState,
        scePadResetOrientation, scePadSetAngularVelocityDeadbandState, scePadSetTiltCorrectionState,
        scePadSetVibrationMode, scePadIsRemoteController, scePadDeviceClassGetExtendedInformation, scePadDeviceClassParseData, scePadResetLightBar,
    ]);
    reg!(r, "libSceMouse", [sceMouseInit, sceMouseOpen, sceMouseClose, sceMouseRead]);
    reg!(r, "libSceAudioIn", [sceAudioInOpen, sceAudioInClose, sceAudioInInput]);
    reg!(r, "libSceVoice", [
        sceVoiceInit, sceVoiceEnd, sceVoiceStart, sceVoiceStop, sceVoiceCreatePort, sceVoiceDeletePort,
        sceVoiceConnectIPortToOPort, sceVoiceDisconnectIPortFromOPort, sceVoiceGetPortInfo, sceVoiceReadFromOPort,
        sceVoiceWriteToIPort, sceVoiceInitHQ, sceVoiceGetPortAttr, sceVoiceSetVolume,
    ]);
    r.func_nid("libSceVoice", "udAxvCePkUs", "udAxvCePkUs (unnamed: a port call)", ds_voice_port_call as *const () as u64);
}

#[cfg(test)]
mod tests {
    use super::motion_of;

    #[test]
    fn a_shaken_pad_swings_and_a_resting_one_reads_one_g_up() {
        assert_eq!(motion_of(false, 123_456), ([0.0, 1.0, 0.0], [0.0; 3]));
        // A quarter of a 6 Hz period in: the swing's peak, 2.5 g to the side.
        let (a, w) = motion_of(true, 1_000_000 / 24);
        assert!((a[0] - 2.5).abs() < 1e-3 && a[1] == 1.0 && (w[2] - 6.0).abs() < 1e-3);
        // Three quarters in: the other way.
        assert!((motion_of(true, 3 * 1_000_000 / 24).0[0] + 2.5).abs() < 1e-3);
    }
}

#[cfg(test)]
mod touch_contact_tests {
    use super::*;
    #[test]
    fn two_contacts_keep_ids_through_lifts_and_compaction() {
        let mut t = TouchContacts::default();
        let a = t.encode(0, [Some((1000, 0, 0)), Some((2000, 1919, 942))]);
        assert_eq!(a[0], 2);
        assert_ne!(a[12], a[20]);
        assert_eq!(&a[16..20], &[127, 7, 174, 3]);
        let b = t.encode(0, [None, Some((2000, 960, 471))]);
        assert_eq!((b[0], b[12]), (1, a[20]));
        let c = t.encode(0, [Some((1001, 0, 0)), Some((2000, 960, 471))]);
        assert_ne!(c[12], a[12]);
        assert_eq!(c[20], a[20]);
        t.encode(0, [None; 2]);
        let d = t.encode(0, [Some((1001, 0, 0)), None]);
        assert_ne!(d[12], c[12]);
    }

    #[test]
    fn clicks_keep_real_fingers_and_empty_clicks_keep_their_halves() {
        use crate::input::*;
        let mut t = TouchContacts::default();
        let a = t.encode(TOUCHPAD_L, [Some((9, 123, 456)), Some((10, 999, 888))]);
        assert_eq!(a[0], 2);
        assert_eq!(&a[8..12], &[123, 0, 200, 1]);
        let a = t.encode(BTN_TOUCHPAD | TOUCH_LEFT | TOUCH_RIGHT, [None; 2]);
        assert_eq!(a[0], 2);
        let b = t.encode(TOUCHPAD_R, [None; 2]);
        assert_eq!((b[0], b[12]), (1, a[20]));
        t.encode(0, [None; 2]);
        assert_ne!(t.encode(TOUCHPAD_R, [None; 2])[12], b[12]);
    }

    #[test]
    fn an_id_wrap_never_reuses_the_other_live_contacts_id() {
        let mut t = TouchContacts::default();
        let first = t.encode(0, [Some((1, 0, 0)), None])[12];
        for source in 2..300 {
            let f = t.encode(0, [Some((1, 0, 0)), Some((source, 0, 0))]);
            assert_eq!(f[12], first);
            assert_ne!(f[20], first);
        }
    }
}
