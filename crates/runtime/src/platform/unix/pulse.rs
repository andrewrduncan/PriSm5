//! Playback through the system's sound server (libpulse: PipeWire's PulseAudio side, or PulseAudio
//! itself), without SDL.
//!
//! SDL holds a device's lock while it opens the device, for as long as that takes to answer, and
//! wants the same lock on the main thread when a device goes: a display that dropped out for a
//! moment while the output was being opened held the window, the controllers and the control file
//! for good (2026-12-30). Here nothing is shared with the main thread, every wait has an end, and
//! the server moves the stream to another device by itself.
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

type P = *mut c_void;

#[repr(C)]
struct SampleSpec { format: c_int, rate: u32, channels: u8 }
#[repr(C)]
struct ChannelMap { channels: u8, map: [c_int; 32] }
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferAttr { maxlength: u32, tlength: u32, prebuf: u32, minreq: u32, fragsize: u32 }
/// The beginning of `pa_sink_info`, all that is read of it.
#[repr(C)]
struct SinkInfo { name: *const c_char, index: u32, description: *const c_char }

const FLOAT32LE: c_int = 5;
const NO_AUTOSPAWN: c_int = 1;
/// The server asks for `minreq` at a time and takes that as the latency wanted.
const EARLY_REQUESTS: c_int = 0x4000;
const READY_CONTEXT: c_int = 4;
const READY_STREAM: c_int = 2;
const RUNNING: c_int = 0;

macro_rules! library {
    ($($name:ident: fn($($a:ty),*) $(-> $r:ty)?;)*) => {
        #[allow(non_snake_case)]
        struct Lib { $($name: unsafe extern "C" fn($($a),*) $(-> $r)?,)* }
        impl Lib {
            fn load() -> Option<Self> {
                if !cfg!(target_os = "linux") { return None; }
                // SAFETY: a system library, never closed; the names and types are its public interface.
                unsafe {
                    let h = libc::dlopen(c"libpulse.so.0".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
                    if h.is_null() { return None; }
                    Some(Self { $($name: {
                        let p = libc::dlsym(h, concat!("pa_", stringify!($name), "\0").as_ptr().cast());
                        if p.is_null() { return None; }
                        std::mem::transmute::<P, unsafe extern "C" fn($($a),*) $(-> $r)?>(p)
                    },)* })
                }
            }
        }
    };
}
library! {
    threaded_mainloop_new: fn() -> P;
    threaded_mainloop_free: fn(P);
    threaded_mainloop_start: fn(P) -> c_int;
    threaded_mainloop_stop: fn(P);
    threaded_mainloop_lock: fn(P);
    threaded_mainloop_unlock: fn(P);
    threaded_mainloop_get_api: fn(P) -> P;
    context_new: fn(P, *const c_char) -> P;
    context_connect: fn(P, *const c_char, c_int, P) -> c_int;
    context_disconnect: fn(P);
    context_unref: fn(P);
    context_get_state: fn(P) -> c_int;
    context_errno: fn(P) -> c_int;
    context_get_sink_info_list: fn(P, extern "C" fn(P, *const SinkInfo, c_int, P), P) -> P;
    operation_get_state: fn(P) -> c_int;
    operation_unref: fn(P);
    operation_cancel: fn(P);
    stream_new: fn(P, *const c_char, *const SampleSpec, *const ChannelMap) -> P;
    stream_connect_playback: fn(P, *const c_char, *const BufferAttr, c_int, P, P) -> c_int;
    stream_disconnect: fn(P) -> c_int;
    stream_unref: fn(P);
    stream_get_state: fn(P) -> c_int;
    stream_get_buffer_attr: fn(P) -> *const BufferAttr;
    stream_writable_size: fn(P) -> usize;
    stream_write: fn(P, *const c_void, usize, P, i64, c_int) -> c_int;
    strerror: fn(c_int) -> *const c_char;
}

fn lib() -> Option<&'static Lib> {
    static LIB: OnceLock<Option<Lib>> = OnceLock::new();
    LIB.get_or_init(Lib::load).as_ref()
}

/// The longest the server may take to answer.
const ANSWER: Duration = Duration::from_secs(2);

/// A connection to the server, with a thread of its own.
struct Server { l: &'static Lib, main: P, context: P }

/// The connection's lock, held.
struct Held<'a>(&'a Server);
impl Drop for Held<'_> { fn drop(&mut self) { unsafe { (self.0.l.threaded_mainloop_unlock)(self.0.main) }; } }

impl Server {
    fn connect() -> Result<Self, String> {
        let l = lib().ok_or("libpulse is not installed")?;
        // SAFETY: the objects are made, used under the loop's lock and freed in `drop`.
        unsafe {
            let main = (l.threaded_mainloop_new)();
            if main.is_null() { return Err("no sound loop".into()); }
            let context = (l.context_new)((l.threaded_mainloop_get_api)(main), c"PriSm5".as_ptr());
            let s = Self { l, main, context };
            if context.is_null() || (l.context_connect)(context, std::ptr::null(), NO_AUTOSPAWN, std::ptr::null_mut()) < 0 || (l.threaded_mainloop_start)(main) < 0 {
                return Err(format!("no connection to the sound server ({})", s.error()));
            }
            s.until("the sound server", || (l.context_get_state)(context), READY_CONTEXT)?;
            Ok(s)
        }
    }
    fn hold(&self) -> Held<'_> {
        unsafe { (self.l.threaded_mainloop_lock)(self.main) };
        Held(self)
    }
    fn error(&self) -> String {
        if self.context.is_null() { return "no memory".into(); }
        // SAFETY: a static text of the library.
        unsafe { CStr::from_ptr((self.l.strerror)((self.l.context_errno)(self.context))) }.to_string_lossy().into_owned()
    }
    /// Waits, `ANSWER` at most, until `state` is `ready`; past it, it has failed or ended.
    fn until(&self, what: &str, state: impl Fn() -> c_int, ready: c_int) -> Result<(), String> {
        let start = Instant::now();
        loop {
            {
                let _held = self.hold();
                let s = state();
                if s == ready { return Ok(()); }
                if s > ready { return Err(format!("{what}: {}", self.error())); }
            }
            if start.elapsed() > ANSWER { return Err(format!("{what} did not answer for {} s", ANSWER.as_secs())); }
            std::thread::sleep(Duration::from_millis(2));
        }
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        // SAFETY: the loop's thread has ended before anything is freed.
        unsafe {
            if !self.context.is_null() {
                let _held = self.hold();
                (self.l.context_disconnect)(self.context);
            }
            (self.l.threaded_mainloop_stop)(self.main);
            if !self.context.is_null() { (self.l.context_unref)(self.context); }
            (self.l.threaded_mainloop_free)(self.main);
        }
    }
}

/// Whether the server answers.
pub fn answers() -> Result<(), String> { Server::connect().map(|_| ()) }

/// The outputs: the server's name for each, and the one people read.
pub fn devices() -> Result<Vec<(String, String)>, String> {
    extern "C" fn each(_: P, info: *const SinkInfo, end: c_int, out: P) {
        if end != 0 || info.is_null() { return; }
        // SAFETY: `out` is the list below, which outlives the operation; the texts are valid in the call.
        unsafe {
            let text = |p: *const c_char| if p.is_null() { String::new() } else { CStr::from_ptr(p).to_string_lossy().into_owned() };
            (*out.cast::<Vec<(String, String)>>()).push((text((*info).name), text((*info).description)));
        }
    }
    let s = Server::connect()?;
    let list = Box::into_raw(Box::<Vec<(String, String)>>::default());
    let op = { let _held = s.hold(); unsafe { (s.l.context_get_sink_info_list)(s.context, each, list.cast()) } };
    let done = if op.is_null() { Err(s.error()) } else { s.until("the list of outputs", || unsafe { (s.l.operation_get_state)(op) }, RUNNING + 1) };
    if !op.is_null() {
        let _held = s.hold();
        unsafe { (s.l.operation_cancel)(op); (s.l.operation_unref)(op) };
    }
    // SAFETY: the operation is over: nothing calls `each` any more.
    let list = unsafe { *Box::from_raw(list) };
    done.map(|()| list)
}

/// A playing stream of the title's channels. Where the output has others the server mixes them, as
/// it does for SDL's.
pub struct Output { server: Server, stream: P, frame: usize }

// SAFETY: every call is made under the loop's lock, from any thread.
unsafe impl Send for Output {}

/// What is asked for: the server takes 1024 frames (21 ms) at a time from a buffer of four times that.
const ASK: u32 = 1024;

impl Output {
    /// `device`: the server's name for the output (`devices`); none, or one that isn't there: the
    /// system's choice, which the stream follows when it changes.
    pub fn open(device: Option<&str>, channels: usize) -> Result<Self, String> {
        match device {
            Some(d) => Self::connect(Some(d), channels).or_else(|e| {
                crate::warn!("audio: the chosen output {d} could not be opened ({e}); the system's is taken");
                Self::connect(None, channels)
            }),
            None => Self::connect(None, channels),
        }
    }
    fn connect(device: Option<&str>, channels: usize) -> Result<Self, String> {
        let server = Server::connect()?;
        let l = server.l;
        // FL FR FC LFE BL BR SL SR, the mixer's order.
        let mut map = ChannelMap { channels: channels as u8, map: [0; 32] };
        map.map[..8].copy_from_slice(&[1, 2, 3, 7, 5, 6, 10, 11]);
        let spec = SampleSpec { format: FLOAT32LE, rate: super::super::RATE, channels: channels as u8 };
        // It plays from the first sample on and never stops to fill up again (`prebuf` 0).
        let ask = (ASK as usize * channels * 4) as u32;
        let attr = BufferAttr { maxlength: u32::MAX, tlength: 4 * ask, prebuf: 0, minreq: ask, fragsize: u32::MAX };
        let device = device.map(|d| CString::new(d).map_err(|e| e.to_string())).transpose()?;
        let mut out = Self { server, stream: std::ptr::null_mut(), frame: channels * 4 };
        {
            let _held = out.server.hold();
            // SAFETY: the arguments live through the calls, which copy them.
            unsafe {
                out.stream = (l.stream_new)(out.server.context, c"game".as_ptr(), &spec, &map);
                if out.stream.is_null() || (l.stream_connect_playback)(out.stream, device.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()), &attr, EARLY_REQUESTS, std::ptr::null_mut(), std::ptr::null_mut()) < 0 {
                    return Err(out.server.error());
                }
            }
        }
        out.server.until("the output", || unsafe { (l.stream_get_state)(out.stream) }, READY_STREAM)?;
        Ok(out)
    }
    /// The buffer as the server has it now (another device may want another).
    fn attr(&self) -> BufferAttr {
        // SAFETY: under the lock; the stream was ready, so there is one.
        unsafe { (self.server.l.stream_get_buffer_attr)(self.stream).as_ref().copied() }
            .unwrap_or(BufferAttr { maxlength: 0, tlength: 4 * ASK * self.frame as u32, prebuf: 0, minreq: ASK * self.frame as u32, fragsize: 0 })
    }
    /// The frames the server takes at a time, so that three of them and a chunk fit its buffer.
    pub fn quantum(&self) -> usize {
        let _held = self.server.hold();
        let a = self.attr();
        (a.minreq.min(a.tlength / 16 * 5) as usize / self.frame).max(1)
    }
    /// The bytes still to play, or up to a `quantum` less: the server tells late what it took.
    pub fn queued(&self) -> Result<usize, String> {
        let _held = self.server.hold();
        // SAFETY: under the lock.
        unsafe {
            if (self.server.l.stream_get_state)(self.stream) != READY_STREAM { return Err(self.server.error()); }
            let room = (self.server.l.stream_writable_size)(self.stream);
            if room == usize::MAX { return Err(self.server.error()); }
            Ok((self.attr().tlength as usize).saturating_sub(room))
        }
    }
    pub fn push(&self, samples: &[f32]) -> Result<(), String> {
        let _held = self.server.hold();
        // SAFETY: under the lock; the samples are copied.
        let r = unsafe { (self.server.l.stream_write)(self.stream, samples.as_ptr().cast(), std::mem::size_of_val(samples), std::ptr::null_mut(), 0, 0) };
        if r < 0 { Err(self.server.error()) } else { Ok(()) }
    }
}
impl Drop for Output {
    fn drop(&mut self) {
        if self.stream.is_null() { return; }
        let _held = self.server.hold();
        // SAFETY: the last use of the stream; the connection goes after it.
        unsafe { (self.server.l.stream_disconnect)(self.stream); (self.server.l.stream_unref)(self.stream) };
    }
}
