//! SDL3 playback (PipeWire/PulseAudio/ALSA according to the installed SDL driver). The shared
//! mixer retains its bounded grain queues; this backend keeps two device buffers queued.
use sdl3::sys::audio::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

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

pub fn run() -> Result<(), String> {
    loop {
        let channels = (super::OUT_CHANNELS.load(Ordering::Relaxed) as usize).clamp(2, 8);
        let generation = super::DEVICE_GEN.load(Ordering::Relaxed);
        let output = Output::new(channels)?;
        let frames = CHUNK;
        // Keep at least two device buffers queued: the device takes a whole buffer at a time
        // (PipeWire's 1024-frame quantum is 21 ms), and a queue shorter than that is padded
        // with silence on every pull, which sounds choppy and robotic.
        let device_frames = output.device_frames();
        let target_frames = (device_frames * 2).max(1920);
        super::LEGACY_BUFFER_FRAMES.store(target_frames + frames, Ordering::Relaxed);
        let frame_bytes = channels * std::mem::size_of::<f32>();
        let mut refill = Refill { target: target_frames, device: device_frames, due: Duration::ZERO };
        let start = std::time::Instant::now();
        crate::info!("audio: SDL3 output, 48000 Hz, {channels} channels, device buffer {device_frames} frames, {:.1} ms queued", target_frames as f64 * 1000.0 / 48000.0);
        let mut buffer = vec![0f32; frames * channels];
        while super::OUT_CHANNELS.load(Ordering::Relaxed) as usize == channels && super::DEVICE_GEN.load(Ordering::Relaxed) == generation {
            match refill.wait(output.queued()? / frame_bytes, start.elapsed()) {
                None => {
                    super::mix_into(&mut buffer, frames, channels);
                    output.push(&buffer)?;
                }
                Some(d) => crate::thread::exact_sleep(d),
            }
        }
    }
}

/// Silence only. Verifies stream creation, queueing and device-clock consumption, not audibility.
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
