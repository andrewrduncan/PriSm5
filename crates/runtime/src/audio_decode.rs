//! Host AAC decoding for the movie player (`avplayer`). macOS has a decoder (AudioToolbox);
//! elsewhere `Aac::new` says there is none, and movies stay silent.

/// What an AAC track's header says of its packets.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Format {
    pub channels: u32,
    pub rate: u32,
    /// Samples per channel in each packet: 1024, or 2048 (HE-AAC at its output rate).
    pub packet_samples: u32,
    /// The track's ES descriptor (an `esds` box's content after its version).
    pub descriptor: Vec<u8>,
}

#[cfg(target_os = "macos")]
pub(crate) use mac::Aac;

#[cfg(not(target_os = "macos"))]
pub(crate) struct Aac;

#[cfg(not(target_os = "macos"))]
impl Aac {
    pub fn new(_: &Format) -> Result<Aac, String> {
        Err("no AAC decoder on this system yet".into())
    }
    pub fn decode(&mut self, _: &[u8], _: &mut Vec<i16>) -> Result<(), String> {
        Ok(())
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use super::Format;
    use std::ffi::c_void;
    use std::ptr::null_mut;

    #[repr(C)]
    #[derive(Default)]
    struct Description {
        rate: f64,
        format: u32,
        flags: u32,
        bytes_per_packet: u32,
        frames_per_packet: u32,
        bytes_per_frame: u32,
        channels: u32,
        bits: u32,
        reserved: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct PacketDescription {
        start: i64,
        variable_frames: u32,
        bytes: u32,
    }

    /// An AudioBufferList of one buffer (the buffers start at 8, as their pointers' alignment has
    /// it).
    #[repr(C)]
    struct BufferList {
        count: u32,
        padding: u32,
        channels: u32,
        bytes: u32,
        data: *mut c_void,
    }

    /// An AudioChannelLayout named by its tag.
    #[repr(C)]
    struct Layout {
        tag: u32,
        bitmap: u32,
        descriptions: u32,
    }

    type Input = extern "C" fn(*mut c_void, *mut u32, *mut BufferList, *mut *mut PacketDescription, *mut c_void) -> i32;

    #[link(name = "AudioToolbox", kind = "framework")]
    unsafe extern "C" {
        fn AudioConverterNew(from: *const Description, to: *const Description, out: *mut *mut c_void) -> i32;
        fn AudioConverterDispose(c: *mut c_void) -> i32;
        fn AudioConverterSetProperty(c: *mut c_void, id: u32, size: u32, data: *const c_void) -> i32;
        fn AudioConverterFillComplexBuffer(c: *mut c_void, input: Input, context: *mut c_void, packets: *mut u32, out: *mut BufferList, descriptions: *mut PacketDescription) -> i32;
    }

    const fn code(s: &[u8; 4]) -> u32 {
        u32::from_be_bytes(*s)
    }

    /// The packet handed to the converter, once; then "no more for now".
    struct Packet<'a> {
        bytes: Option<&'a [u8]>,
        channels: u32,
        description: PacketDescription,
    }
    const NO_MORE: i32 = 1;

    extern "C" fn input(_: *mut c_void, packets: *mut u32, list: *mut BufferList, descriptions: *mut *mut PacketDescription, context: *mut c_void) -> i32 {
        // SAFETY: the converter's own pointers, and `decode`'s `Packet`, which outlives the call.
        unsafe {
            let p = &mut *context.cast::<Packet>();
            let Some(bytes) = p.bytes.take() else {
                *packets = 0;
                return NO_MORE;
            };
            *packets = 1;
            p.description = PacketDescription { start: 0, variable_frames: 0, bytes: bytes.len() as u32 };
            (*list).count = 1;
            (*list).channels = p.channels;
            (*list).bytes = bytes.len() as u32;
            (*list).data = bytes.as_ptr() as *mut c_void;
            if !descriptions.is_null() {
                *descriptions = &mut p.description;
            }
            0
        }
    }

    /// A track's decoder: packets in order in, signed 16-bit interleaved samples out.
    pub(crate) struct Aac {
        converter: *mut c_void,
        channels: u32,
        block: Vec<i16>,
    }

    // SAFETY: the converter may be used from any thread, one at a time.
    unsafe impl Send for Aac {}

    impl Drop for Aac {
        fn drop(&mut self) {
            // SAFETY: made by `new`, owned here.
            unsafe { AudioConverterDispose(self.converter) };
        }
    }

    impl Aac {
        pub fn new(f: &Format) -> Result<Aac, String> {
            let channels = f.channels;
            let from = Description {
                rate: f.rate as f64,
                format: if f.packet_samples == 2048 { code(b"aach") } else { code(b"aac ") },
                frames_per_packet: f.packet_samples,
                channels,
                ..Default::default()
            };
            let to = Description {
                rate: f.rate as f64,
                format: code(b"lpcm"),
                flags: 4 | 8, // signed integer, packed
                bytes_per_packet: 2 * channels,
                frames_per_packet: 1,
                bytes_per_frame: 2 * channels,
                channels,
                bits: 16,
                reserved: 0,
            };
            let mut converter = null_mut();
            // SAFETY: both descriptions live through the call.
            let s = unsafe { AudioConverterNew(&from, &to, &mut converter) };
            if s != 0 || converter.is_null() {
                return Err(format!("AudioConverterNew: {s}"));
            }
            let a = Aac { converter, channels, block: vec![0; (4096 * channels) as usize] };
            // SAFETY: the properties' data live through the calls, which copy them.
            unsafe {
                let s = AudioConverterSetProperty(converter, code(b"dmgc"), f.descriptor.len() as u32, f.descriptor.as_ptr().cast());
                if s != 0 {
                    return Err(format!("AAC descriptor refused: {s}"));
                }
                // The order of a surround track's channels: left, right, centre, LFE, then the
                // surrounds, as the output ports take them (AAC itself has the centre first).
                let tag = match channels {
                    6 => 121 << 16 | 6,
                    8 => 128 << 16 | 8,
                    _ => 0,
                };
                if tag != 0 {
                    let l = Layout { tag, bitmap: 0, descriptions: 0 };
                    let s = AudioConverterSetProperty(converter, code(b"ocl "), size_of::<Layout>() as u32, (&raw const l).cast());
                    if s != 0 {
                        return Err(format!("channel order refused: {s}"));
                    }
                }
            }
            Ok(a)
        }

        /// Decodes one packet, its samples added to `out`.
        pub fn decode(&mut self, packet: &[u8], out: &mut Vec<i16>) -> Result<(), String> {
            let mut p = Packet { bytes: Some(packet), channels: self.channels, description: PacketDescription::default() };
            loop {
                let mut frames = self.block.len() as u32 / self.channels;
                let mut list = BufferList { count: 1, padding: 0, channels: self.channels, bytes: 2 * self.block.len() as u32, data: self.block.as_mut_ptr().cast() };
                // SAFETY: `p`, `list` and the block outlive the call, which writes at most
                // `frames` frames into the block.
                let s = unsafe { AudioConverterFillComplexBuffer(self.converter, input, (&raw mut p).cast(), &mut frames, &mut list, null_mut()) };
                out.extend_from_slice(&self.block[..(frames * self.channels) as usize]);
                match s {
                    NO_MORE => return Ok(()),
                    0 if frames > 0 => {}
                    0 => return Ok(()),
                    s => return Err(format!("AAC packet of {} bytes: {s}", packet.len())),
                }
            }
        }
    }
}
