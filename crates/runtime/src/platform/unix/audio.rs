//! SDL3 playback (PipeWire/PulseAudio/ALSA according to the installed SDL driver). The shared
//! mixer retains its bounded grain queues; this backend keeps two device buffers queued.
use sdl3::sys::audio::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};
static READY: AtomicBool = AtomicBool::new(false);

/// Called once on the main thread. SDL audio stays initialized until process exit because
/// the existing mixer worker has process lifetime.
pub fn initialize() -> Result<(), String> {
    if !READY.load(Ordering::Acquire) {
        if !unsafe { sdl3::sys::init::SDL_InitSubSystem(sdl3::sys::init::SDL_INIT_AUDIO) } {
            return Err(sdl3::get_error().to_string());
        }
        READY.store(true, Ordering::Release);
    }
    super::SPATIAL.store(0, Ordering::Relaxed);
    Ok(())
}

pub fn priority() {} // SDL manages its device thread; the producer does not request realtime policy.

pub unsafe fn devices() -> Result<Vec<(String, String)>, String> {
    if !READY.load(Ordering::Acquire) { return Err("SDL audio is not initialized".into()); }
    let mut count = 0;
    let ids = unsafe { SDL_GetAudioPlaybackDevices(&mut count) };
    if ids.is_null() { return Err(sdl3::get_error().to_string()); }
    let mut out = Vec::new();
    for i in 0..count.max(0) as usize {
        let id = unsafe { *ids.add(i) };
        let name = unsafe { SDL_GetAudioDeviceName(id) };
        if !name.is_null() { out.push((id.0.to_string(), unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned())); }
    }
    unsafe { sdl3::sys::stdinc::SDL_free(ids.cast()) };
    Ok(out)
}

struct Output(*mut SDL_AudioStream);
impl Drop for Output { fn drop(&mut self) { unsafe { SDL_DestroyAudioStream(self.0) }; } }
impl Output {
    fn new(channels: usize) -> Result<Self, String> {
        if !READY.load(Ordering::Acquire) { return Err("SDL audio initialization failed or was skipped".into()); }
        let spec = SDL_AudioSpec { format: SDL_AUDIO_F32, channels: channels as i32, freq: super::RATE as i32 };
        let id = super::output_device().and_then(|s| s.parse::<u32>().ok()).map(SDL_AudioDeviceID).unwrap_or(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK);
        let ptr = unsafe { SDL_OpenAudioDeviceStream(id, &spec, None, std::ptr::null_mut()) };
        if ptr.is_null() { return Err(sdl3::get_error().to_string()); }
        let output = Self(ptr);
        if !unsafe { SDL_ResumeAudioStreamDevice(ptr) } { return Err(sdl3::get_error().to_string()); }
        super::DEVICE_CHANNELS.store(channels as u32, Ordering::Relaxed);
        Ok(output)
    }
    /// The device's buffer in sample frames (PipeWire's quantum, 1024 at 48 kHz by default).
    fn device_frames(&self) -> usize {
        let mut spec = SDL_AudioSpec { format: SDL_AUDIO_F32, channels: 0, freq: 0 };
        let mut frames: core::ffi::c_int = 0;
        let ok = unsafe { SDL_GetAudioDeviceFormat(SDL_GetAudioStreamDevice(self.0), &mut spec, &mut frames) };
        // SDL_GetAudioStreamQueued is in input (48 kHz) frames, while the device can
        // negotiate e.g. 44.1 kHz. Convert the quantum before sizing either queue.
        if ok && frames > 0 && spec.freq > 0 { (frames as usize * 48000).div_ceil(spec.freq as usize) } else { 1024 }
    }
    fn queued(&self) -> Result<usize, String> {
        let bytes = unsafe { SDL_GetAudioStreamQueued(self.0) };
        if bytes < 0 { Err(sdl3::get_error().to_string()) } else { Ok(bytes as usize) }
    }
    fn push(&self, samples: &[f32]) -> Result<(), String> {
        if !unsafe { SDL_PutAudioStreamData(self.0, samples.as_ptr().cast(), std::mem::size_of_val(samples) as i32) } { return Err(sdl3::get_error().to_string()); }
        Ok(())
    }
}

/// Frames mixed at a time: the smallest grain titles hand over (5.3 ms).
const CHUNK: usize = 256;

/// When the queue is refilled. The device takes a whole buffer at a time (1024 frames, 21 ms),
/// and a console a grain at a time: refilled at once, a title that waits for each of its grains
/// to be taken runs in steps of the device's buffer. (Jak and Daxter: The Lost Frontier keeps a
/// PSP's time by them: 19 of its movie's 30 frames a second were shown.) So the chunks are taken
/// evenly, a little faster than they play.
struct Refill {
    target: usize,
    device: usize,
    /// The next chunk's time, from any fixed start.
    due: Duration,
}
impl Refill {
    /// How long to wait before the next chunk is mixed, with `queued` frames in the queue at
    /// `now`; none: it is wanted now.
    fn wait(&mut self, queued: usize, now: Duration) -> Option<Duration> {
        if queued >= self.target {
            return Some(Duration::from_millis(1));
        }
        // (Less than a device buffer below the target: there is time.)
        if queued + self.device >= self.target && now < self.due {
            return Some(self.due - now);
        }
        let step = Duration::from_secs_f64(CHUNK as f64 / super::RATE as f64 * 15.0 / 16.0);
        self.due = self.due.max(now.saturating_sub(step / 4)) + step;
        None
    }
}


/// What `drive` needs of an output device (a test has its own).
trait Device: Sized + Send + 'static {
    fn open(channels: usize) -> Result<Self, String>;
    fn quantum(&self) -> usize;
    fn queued_bytes(&self) -> Result<usize, String>;
    fn put(&self, samples: &[f32]) -> Result<(), String>;
}

// SAFETY: SDL's audio stream calls may come from any thread; the stream has one owner at a time.
unsafe impl Send for Output {}

impl Device for Output {
    fn open(channels: usize) -> Result<Self, String> { Self::new(channels) }
    fn quantum(&self) -> usize { self.device_frames() }
    fn queued_bytes(&self) -> Result<usize, String> { self.queued() }
    fn put(&self, samples: &[f32]) -> Result<(), String> { self.push(samples) }
}

/// A device whose queue hasn't gone down for this long takes no sound any more.
const STALLED: Duration = Duration::from_millis(500);
/// The same for one that has never taken any: some take seconds to begin.
const SLOW_START: Duration = Duration::from_secs(3);
/// After a loss the title's sound waits this long for the new device, then goes on unheard.
const PATIENCE: Duration = Duration::from_millis(100);
/// Between two attempts to open it when that fails.
const REOPEN: Duration = Duration::from_secs(2);

/// Whether the device still takes sound, by its queue's level.
struct Watch { level: usize, taken: Instant, proven: bool }
impl Watch {
    fn new(now: Instant) -> Self { Self { level: 0, taken: now, proven: false } }
    fn put(&mut self, bytes: usize) { self.level += bytes; }
    /// The queue holds `level` now: how long it hasn't gone down.
    fn still(&mut self, now: Instant, level: usize) -> Duration {
        if level < self.level { (self.taken, self.proven) = (now, true); }
        self.level = level;
        now.saturating_duration_since(self.taken)
    }
    fn stalled(&self, still: Duration) -> bool { still >= if self.proven { STALLED } else { SLOW_START } }
}

/// Opens a device in place of `old` on a thread of its own: closing one that hangs may hang too.
fn reopen<D: Device>(old: Option<D>, channels: usize) -> mpsc::Receiver<Result<D, String>> {
    let (tx, rx) = mpsc::channel();
    let spawned = std::thread::Builder::new().name("audio-reopen".into()).spawn(move || {
        drop(old);
        let _ = tx.send(D::open(channels));
    });
    if let Err(e) = spawned { crate::warn!("audio: no thread to open the output again: {e}"); }
    rx
}

pub fn run() -> Result<(), String> {
    drive::<Output>(|| false, super::mix_into)
}

/// Whether an output device that stops is opened again (`DS_AUDIO_REOPEN=0`: a silent one is waited
/// for, and one that reports an error ends the output).
fn reopens() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_AUDIO_REOPEN").ok().as_deref() != Some("0"))
}

/// Feeds the device. One that goes away or takes nothing (its display off for a moment, a cable, a
/// sound server that starts again) is opened again until it takes sound, and the mix goes on in
/// real time meanwhile, unheard: a title that asks how full its queue is hears "full" otherwise
/// and never pushes again (Ghost of Yotei, 2026-12-30: no film, a black screen for good).
/// An output that can't be opened at the start is an error.
fn drive<D: Device>(done: impl Fn() -> bool, mix: impl Fn(&mut [f32], usize, usize)) -> Result<(), String> {
    const FRAMES: usize = CHUNK;
    let (mut first, mut lost) = (true, false);
    while !done() {
        let channels = (super::OUT_CHANNELS.load(Ordering::Relaxed) as usize).clamp(2, 8);
        let generation = super::DEVICE_GEN.load(Ordering::Relaxed);
        let same = || !done() && super::OUT_CHANNELS.load(Ordering::Relaxed) as usize == channels && super::DEVICE_GEN.load(Ordering::Relaxed) == generation;
        let mut buffer = vec![0f32; FRAMES * channels];
        let mut device = match D::open(channels) {
            Ok(d) => Some(d),
            Err(e) if first => return Err(e),
            Err(e) => { crate::warn!("audio: the output could not be opened ({e}); it is tried again"); None }
        };
        first = false;
        while same() {
            if let Some(d) = device.take() {
                // Keep at least two device buffers queued: the device takes a whole buffer at a time
                // (PipeWire's 1024-frame quantum is 21 ms), and a queue shorter than that is padded
                // with silence on every pull, which sounds choppy and robotic.
                let quantum = d.quantum();
                let target_frames = (quantum * 2).max(1920);
                super::LEGACY_BUFFER_FRAMES.store(target_frames + FRAMES, Ordering::Relaxed);
                let frame_bytes = channels * std::mem::size_of::<f32>();
                let mut refill = Refill { target: target_frames, device: quantum, due: Duration::ZERO };
                let start = Instant::now();
                crate::info!("audio: SDL3 output, 48000 Hz, {channels} channels, device buffer {quantum} frames, {:.1} ms queued", target_frames as f64 * 1000.0 / 48000.0);
                let patience = if lost { PATIENCE.max(Duration::from_secs_f64(4.0 * quantum as f64 / super::RATE as f64)) } else { STALLED };
                let mut watch = Watch::new(Instant::now());
                let why = loop {
                    if !same() { break None; }
                    let level = match d.queued_bytes() { Ok(n) => n, Err(e) => break Some(e) };
                    let still = watch.still(Instant::now(), level);
                    if reopens() && watch.stalled(still) { break Some(format!("it took no sound for {} ms", still.as_millis())); }
                    match refill.wait(level / frame_bytes, start.elapsed()) {
                        None => {
                            mix(&mut buffer, FRAMES, channels);
                            if let Err(e) = d.put(&buffer) { break Some(e); }
                            watch.put(std::mem::size_of_val(&buffer[..]));
                        }
                        Some(_) if reopens() && still >= patience => {
                            // The title's grains keep their pace while the device takes none.
                            mix(&mut buffer, FRAMES, channels);
                            crate::thread::exact_sleep(Duration::from_secs_f64(FRAMES as f64 / super::RATE as f64));
                        }
                        Some(wait) => crate::thread::exact_sleep(wait),
                    }
                };
                let Some(why) = why else { break };
                if !reopens() { return Err(why); }
                if !lost || watch.proven {
                    crate::warn!("audio: the output device stopped ({why}); it is opened again, the title's sound goes on unheard until it takes some");
                }
                lost = true;
                device = unheard(reopen(Some(d), channels), &same, &mix, &mut buffer, channels);
            } else {
                device = unheard(reopen(None, channels), &same, &mix, &mut buffer, channels);
            }
        }
    }
    Ok(())
}

/// Mixes in real time, for no one, until the device is open again: None: that failed (after
/// `REOPEN`), or the output is wanted otherwise now.
fn unheard<D: Device>(opened: mpsc::Receiver<Result<D, String>>, same: &impl Fn() -> bool, mix: &impl Fn(&mut [f32], usize, usize), buffer: &mut [f32], channels: usize) -> Option<D> {
    let frames = buffer.len() / channels;
    let (start, mut mixed, mut failed) = (Instant::now(), 0u64, false);
    while same() {
        if !failed {
            match opened.try_recv() {
                Ok(Ok(d)) => return Some(d),
                Err(mpsc::TryRecvError::Empty) => {}
                Ok(Err(_)) | Err(mpsc::TryRecvError::Disconnected) => failed = true,
            }
        }
        if failed && start.elapsed() >= REOPEN { return None; }
        mix(buffer, frames, channels);
        mixed += frames as u64;
        let due = start + Duration::from_secs_f64(mixed as f64 / super::RATE as f64);
        std::thread::sleep(due.saturating_duration_since(Instant::now()));
    }
    None
}

pub fn smoke_test() -> Result<(), String> {
    initialize()?;
    let output = Output::new(2)?;
    let driver = unsafe { SDL_GetCurrentAudioDriver() };
    let driver = if driver.is_null() { "unknown".into() } else { unsafe { std::ffi::CStr::from_ptr(driver) }.to_string_lossy() };
    let device = unsafe { SDL_GetAudioStreamDevice(output.0) };
    let seconds = std::env::var("DS_AUDIO_CHECK_SECONDS").ok().and_then(|s| s.parse::<u64>().ok()).unwrap_or(2).clamp(1, 60);
    println!("SDL audio check: driver={driver} device={} duration={seconds}s rate=48000 channels=2 format=F32 silence=true", device.0);
    let buffer = vec![0f32; 480 * 2];
    let started = std::time::Instant::now();
    let mut submitted = 0usize;
    let mut last_consumed = 0;
    let mut reported = 0;
    while started.elapsed().as_secs() < seconds {
        let mut queued = output.queued()?;
        while queued < buffer.len() * 8 {
            output.push(&buffer)?;
            submitted += buffer.len() * 4;
            queued += buffer.len() * 4;
        }
        let elapsed = started.elapsed().as_secs();
        if elapsed > reported {
            reported = elapsed;
            let consumed = submitted.saturating_sub(output.queued()?);
            let paused = unsafe { SDL_AudioDevicePaused(device) };
            println!("SDL audio stream: elapsed={elapsed}s paused={paused} submitted_bytes={submitted} consumed_bytes={consumed} queued_bytes={}", output.queued()?);
            if paused || (elapsed > 2 && consumed == last_consumed) { return Err("audio stream stopped consuming silence".into()); }
            last_consumed = consumed;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    let consumed = submitted.saturating_sub(output.queued()?);
    println!("SDL audio check complete: driver={driver} elapsed={:.3}s consumed_bytes={consumed}; queue consumption is not proof of audibility", started.elapsed().as_secs_f64());
    if consumed == 0 { Err("audio queue did not drain".into()) } else { Ok(()) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use std::sync::atomic::AtomicUsize;

    static OPENED: AtomicUsize = AtomicUsize::new(0);
    static HEARD: AtomicUsize = AtomicUsize::new(0);

    /// Takes sound in real time; the first one stops after 100 ms, the second can't be opened.
    struct Fake { nth: usize, since: Instant, put: Mutex<usize> }
    impl Fake {
        fn left(&self) -> usize {
            let put = *self.put.lock().unwrap();
            let t = if self.nth == 0 { self.since.elapsed().min(Duration::from_millis(100)) } else { self.since.elapsed() };
            put.saturating_sub((t.as_secs_f64() * 48_000.0) as usize * 8)
        }
    }
    impl Device for Fake {
        fn open(_: usize) -> Result<Self, String> {
            let nth = OPENED.fetch_add(1, Ordering::SeqCst);
            if nth == 1 { return Err("no device".into()); }
            Ok(Self { nth, since: Instant::now(), put: Mutex::new(0) })
        }
        fn quantum(&self) -> usize { 1024 }
        fn queued_bytes(&self) -> Result<usize, String> { Ok(self.left()) }
        fn put(&self, s: &[f32]) -> Result<(), String> {
            *self.put.lock().unwrap() += std::mem::size_of_val(s);
            if self.nth == 2 { HEARD.fetch_add(1, Ordering::SeqCst); }
            Ok(())
        }
    }

    /// The title's sound is taken on at its pace while the device is gone, and heard again after.
    #[test]
    fn a_device_that_stops_is_opened_again_and_the_mix_goes_on() {
        let t = Instant::now();
        let mixes = Mutex::new(Vec::new());
        drive::<Fake>(|| HEARD.load(Ordering::SeqCst) >= 30 || t.elapsed() > Duration::from_secs(10), |_, _, _| mixes.lock().unwrap().push(t.elapsed())).unwrap();
        assert!(t.elapsed() < Duration::from_secs(10), "never heard again");
        assert_eq!(OPENED.load(Ordering::SeqCst), 3);
        let m = mixes.into_inner().unwrap();
        let longest = m.windows(2).map(|w| w[1] - w[0]).max().unwrap();
        assert!(longest < STALLED + Duration::from_millis(300), "the title waited {longest:?}");
        let away = m.iter().filter(|d| (1000..2000).contains(&d.as_millis())).count();
        let expected = super::super::RATE as usize / CHUNK;
        assert!((expected * 4 / 5..=expected * 6 / 5).contains(&away), "{away} mixes of {CHUNK} frames in a second without a device");
    }

    #[test]
    fn only_a_queue_that_stays_as_it_is_is_a_stall() {
        let t = Instant::now();
        let at = |ms| t + Duration::from_millis(ms);
        let mut w = Watch::new(t);
        w.put(100);
        let d = w.still(at(2999), 100);
        assert!(!w.stalled(d), "a slow start");
        let d = w.still(at(3000), 100);
        assert!(w.stalled(d));
        let d = w.still(at(3010), 90);
        assert!(!w.stalled(d) && w.proven);
        w.put(10);
        let d = w.still(at(3509), 100);
        assert!(!w.stalled(d));
        let d = w.still(at(3510), 100);
        assert!(w.stalled(d));
    }
    /// A device that takes 1024 frames every 21.3 ms: it always finds them, and the chunks come
    /// a few milliseconds apart, none in a burst.
    #[test]
    fn a_device_that_takes_much_at_once_is_refilled_evenly() {
        let device = 1024;
        let mut r = Refill { target: 2 * device, device, due: Duration::ZERO };
        let us = Duration::from_micros;
        let period = us(device as u64 * 1_000_000 / 48000);
        let (mut queued, mut now, mut pull) = (0usize, Duration::ZERO, us(5000));
        let mut taken = Vec::new();
        while now < Duration::from_secs(4) {
            if now >= pull {
                assert!(queued >= device, "{queued} frames at {now:?}");
                queued -= device;
                pull += period;
            }
            match r.wait(queued, now) {
                None => {
                    queued += CHUNK;
                    taken.push(now);
                }
                Some(d) => now += d.min(us(100)),
            }
        }
        let steady = &taken[taken.len() / 2..];
        for w in steady.windows(2) {
            let gap = w[1] - w[0];
            assert!(gap > us(3000) && gap < us(8000), "{gap:?}");
        }
    }
}
