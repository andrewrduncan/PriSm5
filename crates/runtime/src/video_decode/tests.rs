use super::*;

const FIXTURE: &[u8] = include_bytes!("fixtures/avc-b-frames.h264");
const FRAMES: usize = 24;
const GOP: usize = 8;

fn units() -> Vec<Vec<u8>> {
    let mut access_units = Vec::<Vec<u8>>::new();
    for nal in h264::nal_units(FIXTURE) {
        if nal[0] & 0x1f == 9 {
            access_units.push(Vec::new());
        }
        let current = access_units
            .last_mut()
            .expect("fixture must start with an access-unit delimiter");
        current.extend_from_slice(&[0, 0, 0, 1]);
        current.extend_from_slice(nal);
    }
    assert_eq!(access_units.len(), FRAMES);
    access_units
}

fn pictures(mut decoder: Decoder, units: &[Vec<u8>]) -> Vec<Picture> {
    let mut output = Vec::new();
    for unit in units {
        output.extend(decoder.decode(unit).unwrap());
    }
    output.extend(decoder.drain().unwrap());
    assert!(decoder.drain().unwrap().is_empty());
    assert_eq!(output.len(), FRAMES);
    output
}

fn fingerprint(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3)
    })
}

#[test]
fn missing_libva_falls_back_and_preserves_guest_nv12() {
    let decoder = Decoder::select(Layout::VideoDec2, Err("libva.so.2 missing".into())).unwrap();
    assert!(matches!(decoder.backend, Backend::Software(_)));
    let frames = pictures(decoder, &units());
    for frame in &frames {
        assert_eq!((frame.width, frame.height), (96, 54));
        assert_eq!(frame.nv12.len(), 256 * 64 * 3 / 2);
        assert!(frame.nv12[96..256].iter().all(|&y| y == 16));
        assert!(frame.nv12[54 * 256..64 * 256].iter().all(|&y| y == 16));
        assert!(
            frame.nv12[64 * 256 + 96..65 * 256]
                .iter()
                .all(|&uv| uv == 128)
        );
    }
    assert_ne!(
        fingerprint(&frames[0].nv12),
        fingerprint(&frames[FRAMES - 1].nv12)
    );
}

struct Failure {
    decoder: Software,
    decoded: usize,
    inputs: usize,
    fail_at: usize,
}

impl HardwareDecoder for Failure {
    fn decode(&mut self, unit: &[u8], _gop: u64) -> Result<Vec<HardwarePicture>, String> {
        let index = self.inputs;
        self.inputs += 1;
        if index == self.fail_at {
            return Err("injected VA-API decode error".into());
        }
        let frames = self.decoder.decode(unit, Layout::VideoDec2)?;
        Ok(frames
            .into_iter()
            .map(|picture| {
                let gop = (self.decoded / GOP) as u64;
                self.decoded += 1;
                HardwarePicture { picture, gop }
            })
            .collect())
    }

    fn drain(&mut self) -> Vec<HardwarePicture> {
        unreachable!("the hardware decoder must have failed before drain")
    }
}

#[test]
fn decode_failure_replays_delayed_pictures_without_duplicates() {
    let units = units();
    let baseline = pictures(Decoder::with_software(Layout::VideoDec2).unwrap(), &units);
    for fail_at in [0, 6, 8, 9, 13, 17, 22] {
        let hardware = Failure {
            decoder: Software::new().unwrap(),
            decoded: 0,
            inputs: 0,
            fail_at,
        };
        let actual = pictures(
            Decoder::with_hardware(Layout::VideoDec2, Box::new(hardware)),
            &units,
        );
        for (i, (cpu, fallback)) in baseline.iter().zip(&actual).enumerate() {
            assert_eq!(
                fingerprint(&cpu.nv12),
                fingerprint(&fallback.nv12),
                "failure at AU {fail_at}, display frame {i}"
            );
        }
    }
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
#[test]
#[ignore = "requires a VA-API AMD/Intel render node under gpu.lock"]
fn vaapi_matches_openh264_frame_hashes() {
    let units = units();
    compare_hardware(Layout::VideoDec2, &units);

    // AvPlayer submits parameter sets separately and supplies its own pitch.
    let mut packets = vec![Vec::new()];
    for unit in &units {
        let mut sample = Vec::new();
        for nal in h264::nal_units(unit) {
            let target = if matches!(nal[0] & 31, h264::nal::SPS | h264::nal::PPS) {
                if packets.len() > 1 {
                    continue;
                }
                &mut packets[0]
            } else {
                &mut sample
            };
            target.extend_from_slice(&[0, 0, 0, 1]);
            target.extend_from_slice(nal);
        }
        packets.push(sample);
    }
    compare_hardware(
        Layout::AvPlayer {
            width: 96,
            pitch: 128,
            rows: 54,
        },
        &packets,
    );
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
fn compare_hardware(layout: Layout, units: &[Vec<u8>]) {
    let baseline = pictures(Decoder::with_software(layout).unwrap(), &units);
    // Exercise normal backend selection and check the backend after decode
    // so a software fallback cannot turn a hardware error into a pass.
    let mut decoder = Decoder::new(layout).unwrap();
    assert!(matches!(decoder.backend, Backend::Hardware { .. }));
    let mut actual = Vec::new();
    for unit in units {
        actual.extend(decoder.decode(unit).unwrap());
        assert!(matches!(decoder.backend, Backend::Hardware { .. }));
    }
    actual.extend(decoder.drain().unwrap());
    assert_eq!(actual.len(), baseline.len());
    for (i, (cpu, gpu)) in baseline.iter().zip(&actual).enumerate() {
        assert_eq!(
            (cpu.width, cpu.height, cpu.nv12.len()),
            (gpu.width, gpu.height, gpu.nv12.len())
        );
        let hashes = (fingerprint(&cpu.nv12), fingerprint(&gpu.nv12));
        if hashes.0 != hashes.1 {
            let max = cpu
                .nv12
                .iter()
                .zip(&gpu.nv12)
                .map(|(&a, &b)| a.abs_diff(b))
                .max()
                .unwrap();
            assert!(
                max <= 1,
                "frame {i}: {hashes:016x?}, max NV12 sample delta {max} exceeds one code value"
            );
        }
        eprintln!(
            "frame {i}: OpenH264 {:016x}, VA-API {:016x}",
            hashes.0, hashes.1
        );
    }
}

#[test]
fn software_override_decodes_without_hardware() {
    let decoder = Decoder::configured(Layout::VideoDec2, Some("software")).unwrap();
    assert!(matches!(decoder.backend, Backend::Software(_)));
    pictures(decoder, &units());
}

#[test]
fn full_replay_history_switches_before_the_current_packet() {
    let hardware = Failure {
        decoder: Software::new().unwrap(),
        decoded: 0,
        inputs: 0,
        fail_at: usize::MAX,
    };
    let mut decoder = Decoder::with_hardware(Layout::VideoDec2, Box::new(hardware));
    let units = units();
    let baseline = pictures(Decoder::with_software(Layout::VideoDec2).unwrap(), &units);
    let mut actual = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        if i == 6 {
            let Backend::Hardware { replay, .. } = &mut decoder.backend else {
                panic!("early fallback");
            };
            replay.simulate_full_history();
        }
        actual.extend(decoder.decode(unit).unwrap());
    }
    assert!(matches!(decoder.backend, Backend::Software(_)));
    actual.extend(decoder.drain().unwrap());
    assert_eq!(actual.len(), baseline.len());
    for (a, b) in actual.iter().zip(baseline) {
        assert_eq!(fingerprint(&a.nv12), fingerprint(&b.nv12));
    }
}
