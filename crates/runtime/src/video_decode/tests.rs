use super::*;

const FIXTURE: &[u8] = include_bytes!("fixtures/avc-b-frames.h264");
const FRAMES: usize = 24;
const GOP: usize = 8;

pub(super) fn units() -> Vec<Vec<u8>> {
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
    for (i, unit) in units.iter().enumerate() {
        output.extend(decoder.decode_tagged(unit, 1000 + i as u64).unwrap());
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
    fn decode(&mut self, unit: &[u8], _gop: u64, tag: u64) -> Result<Vec<HardwarePicture>, String> {
        let index = self.inputs;
        self.inputs += 1;
        if index == self.fail_at {
            return Err("injected VA-API decode error".into());
        }
        let frames = self.decoder.decode(unit, Layout::VideoDec2, tag)?;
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
            assert_eq!(cpu.tag, fallback.tag, "failure at AU {fail_at}, tag of display frame {i}");
            assert_eq!(
                fingerprint(&cpu.nv12),
                fingerprint(&fallback.nv12),
                "failure at AU {fail_at}, display frame {i}"
            );
        }
    }
}

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64")))]
#[test]
#[cfg_attr(target_os = "linux", ignore = "requires a VA-API AMD/Intel render node under gpu.lock")]
fn the_hardware_matches_openh264_frame_hashes() {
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

#[cfg(any(all(target_os = "linux", target_endian = "little"), all(target_os = "macos", target_arch = "aarch64")))]
fn compare_hardware(layout: Layout, units: &[Vec<u8>]) {
    let baseline = pictures(Decoder::with_software(layout).unwrap(), &units);
    // Exercise normal backend selection and check the backend after decode
    // so a software fallback cannot turn a hardware error into a pass.
    let mut decoder = Decoder::new(layout).unwrap();
    assert!(matches!(decoder.backend, Backend::Hardware { .. }));
    let mut actual = Vec::new();
    for (i, unit) in units.iter().enumerate() {
        actual.extend(decoder.decode_tagged(unit, 1000 + i as u64).unwrap());
        assert!(matches!(decoder.backend, Backend::Hardware { .. }));
    }
    actual.extend(decoder.drain().unwrap());
    assert_eq!(actual.len(), baseline.len());
    for (i, (cpu, gpu)) in baseline.iter().zip(&actual).enumerate() {
        assert_eq!(cpu.tag, gpu.tag, "tag of display frame {i}");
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
            "frame {i}: OpenH264 {:016x}, {HARDWARE} {:016x}",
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
        actual.extend(decoder.decode_tagged(unit, 1000 + i as u64).unwrap());
    }
    assert!(matches!(decoder.backend, Backend::Software(_)));
    actual.extend(decoder.drain().unwrap());
    assert_eq!(actual.len(), baseline.len());
    for (a, b) in actual.iter().zip(baseline) {
        assert_eq!(a.tag, b.tag);
        assert_eq!(fingerprint(&a.nv12), fingerprint(&b.nv12));
    }
}

#[test]
fn tagged_software_preserves_every_input_number() {
    let mut decoder = Decoder::with_software(Layout::VideoDec2).unwrap();
    let mut output = Vec::new();
    for (i, unit) in units().iter().enumerate() {
        output.extend(decoder.decode_tagged(unit, 1000 + i as u64).unwrap());
    }
    output.extend(decoder.drain().unwrap());
    assert_eq!(output.len(), FRAMES);
    let mut tags: Vec<_> = output.iter().map(|p| p.tag).collect();
    tags.sort_unstable();
    assert_eq!(tags, (1000..1000 + FRAMES as u64).collect::<Vec<_>>(), "every B-frame must carry its own access unit number");
}

#[test]
fn raw_software_keeps_the_unchanged_wrappers_displayed_bytes() {
    let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
    let mut old = OpenH264::with_api_config(openh264::OpenH264API::from_source(), config).unwrap();
    let units = units();
    let mut reference = Vec::new();
    for unit in &units {
        if let Some(yuv) = old.decode(unit).unwrap() { reference.push(nv12(&yuv, 96, 256, 64)); }
    }
    for yuv in old.flush_remaining().unwrap() { reference.push(nv12(&yuv, 96, 256, 64)); }
    let actual = pictures(Decoder::with_software(Layout::VideoDec2).unwrap(), &units);
    assert_eq!(reference.len(), actual.len());
    for (i, (expected, picture)) in reference.iter().zip(actual).enumerate() {
        assert_eq!(*expected, picture.nv12, "raw API must preserve displayed bytes at frame {i}");
    }
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
#[test]
#[ignore = "requires a generated 4K AVC clip, VA-API and gpu.lock"]
fn six_pairs_of_the_same_video_decoder() {
    fn cpu_ns() -> u128 {
        let mut t = libc::timespec { tv_sec: 0, tv_nsec: 0 };
        // SAFETY: t is a writable timespec; the clock includes this process's decoder threads.
        assert_eq!(unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut t) }, 0);
        t.tv_sec as u128 * 1_000_000_000 + t.tv_nsec as u128
    }
    let data = std::fs::read(std::env::var("DS_VIDEO_BENCH_H264").unwrap()).unwrap();
    let mut packets = Vec::<Vec<u8>>::new();
    for nal in h264::nal_units(&data) {
        if nal[0] & 31 == 9 { packets.push(Vec::new()); }
        let packet = packets.last_mut().expect("the generated clip starts with an access-unit delimiter");
        packet.extend_from_slice(&[0, 0, 0, 1]);
        packet.extend_from_slice(nal);
    }
    assert!((32..=60).contains(&packets.len()));
    let mut baseline = Vec::new();
    let mut software = Decoder::with_software(Layout::VideoDec2).unwrap();
    for (i, packet) in packets.iter().enumerate() { baseline.extend(software.decode_tagged(packet, 1000 + i as u64).unwrap()); }
    baseline.extend(software.drain().unwrap());
    drop(software);
    assert_eq!(baseline.len(), packets.len());
    assert!(baseline.iter().all(|p| (p.width, p.height) == (3840, 2160)));
    // The old software wrapper must remain byte-identical at the target resolution too.
    let config = DecoderConfig::new().flush_after_decode(Flush::NoFlush);
    let mut wrapped = OpenH264::with_api_config(openh264::OpenH264API::from_source(), config).unwrap();
    let mut old_pixels = Vec::new();
    for packet in &packets {
        if let Some(yuv) = wrapped.decode(packet).unwrap() { old_pixels.push(nv12(&yuv, 3840, 3840, 2160)); }
    }
    for yuv in wrapped.flush_remaining().unwrap() { old_pixels.push(nv12(&yuv, 3840, 3840, 2160)); }
    assert_eq!(old_pixels.len(), baseline.len());
    for (i, (old, current)) in old_pixels.iter().zip(&baseline).enumerate() {
        assert!(*old == current.nv12, "unchanged OpenH264 wrapper differs at display frame {i}");
    }
    drop(old_pixels);
    drop(wrapped);
    // Independent FFmpeg software output is the native decoder's exact reference.
    let native_reference = std::fs::read(std::env::var("DS_VIDEO_BENCH_NV12").unwrap()).unwrap();
    let frame_bytes = 3840 * 2160 * 3 / 2;
    assert_eq!(native_reference.len(), baseline.len() * frame_bytes);
    eprintln!("VIDEO_REFERENCE frames={} old_wrapper_equal=1 hardware_golden=FFmpeg_exact", baseline.len());
    let run = |hardware: bool| {
        let mut decoder = if hardware { Decoder::new(Layout::VideoDec2).unwrap() } else { Decoder::with_software(Layout::VideoDec2).unwrap() };
        let mut next = 0;
        let mut max_delta = 0u8;
        let (mut wall, mut cpu) = (0u128, 0u128);
        let mut check = |pictures: Vec<Picture>| {
            for picture in pictures {
                let expected = &baseline[next];
                assert_eq!((picture.width, picture.height, picture.tag, picture.nv12.len()), (expected.width, expected.height, expected.tag, expected.nv12.len()));
                let expected_pixels = if hardware { &native_reference[next * frame_bytes..(next + 1) * frame_bytes] } else { &expected.nv12[..] };
                let delta = picture.nv12.iter().zip(expected_pixels).map(|(&a, &b)| a.abs_diff(b)).max().unwrap_or(0);
                max_delta = max_delta.max(delta);
                assert!(delta == 0, "hardware={hardware}, display frame {next}: reference sample delta {delta}");
                next += 1;
            }
        };
        for (i, packet) in packets.iter().enumerate() {
            let c = cpu_ns();
            let w = std::time::Instant::now();
            let pictures = decoder.decode_tagged(packet, 1000 + i as u64).unwrap();
            wall += w.elapsed().as_nanos();
            cpu += cpu_ns() - c;
            if hardware { assert!(matches!(decoder.backend, Backend::Hardware { .. }), "fallback is not a hardware timing"); }
            check(pictures);
        }
        let c = cpu_ns();
        let w = std::time::Instant::now();
        let pictures = decoder.drain().unwrap();
        wall += w.elapsed().as_nanos();
        cpu += cpu_ns() - c;
        check(pictures);
        assert_eq!(next, baseline.len());
        (wall, cpu, max_delta)
    };
    // Accuracy before timing: complete native decode must match the independent software reference exactly.
    let accurate = run(true);
    eprintln!("VIDEO_ACCURATE frames={} max_delta={}", baseline.len(), accurate.2);
    let (mut wall_wins, mut cpu_wins) = (0, 0);
    for pair in 0..6 {
        let (sw, hw) = if pair % 2 == 0 { (run(false), run(true)) } else { let hw = run(true); (run(false), hw) };
        wall_wins += u32::from(hw.0 < sw.0);
        cpu_wins += u32::from(hw.1 < sw.1);
        eprintln!("VIDEO_RACE pair={pair} order={} sw_wall_ns={} hw_wall_ns={} sw_cpu_ns={} hw_cpu_ns={} max_delta={}", if pair % 2 == 0 { "SW,HW" } else { "HW,SW" }, sw.0, hw.0, sw.1, hw.1, hw.2);
    }
    eprintln!("VIDEO_RACE_RESULT wall_wins={wall_wins}/6 cpu_wins={cpu_wins}/6");
    assert!(wall_wins >= 5 || cpu_wins >= 5, "hardware must win on time or processor time in at least five alternating pairs");
}

#[cfg(all(target_os = "linux", target_endian = "little"))]
#[test]
#[ignore = "diagnostic output for a generated 4K clip; requires VA-API and gpu.lock"]
fn generated_video_outputs_for_independent_comparison() {
    use std::io::Write;
    let data = std::fs::read(std::env::var("DS_VIDEO_BENCH_H264").unwrap()).unwrap();
    let mut packets = Vec::<Vec<u8>>::new();
    for nal in h264::nal_units(&data) {
        if nal[0] & 31 == 9 { packets.push(Vec::new()); }
        let packet = packets.last_mut().expect("access-unit delimiter");
        packet.extend_from_slice(&[0, 0, 0, 1]); packet.extend_from_slice(nal);
    }
    let prefix = std::env::var("DS_VIDEO_DUMP_PREFIX").unwrap();
    for hardware in [false, true] {
        let name = if hardware { "vaapi" } else { "openh264" };
        let mut decoder = if hardware { Decoder::new(Layout::VideoDec2).unwrap() } else { Decoder::with_software(Layout::VideoDec2).unwrap() };
        let mut file = std::fs::File::create(format!("{prefix}-{name}.nv12")).unwrap();
        let mut count = 0;
        let mut save = |pictures: Vec<Picture>| {
            for p in pictures {
                assert_eq!((p.width, p.height, p.nv12.len()), (3840, 2160, 3840 * 2160 * 3 / 2));
                file.write_all(&p.nv12).unwrap();
                eprintln!("VIDEO_DUMP {name} frame={count} tag={} hash={:016x}", p.tag, fingerprint(&p.nv12));
                count += 1;
            }
        };
        for (i, packet) in packets.iter().enumerate() {
            let pictures = decoder.decode_tagged(packet, 1000 + i as u64).unwrap();
            if hardware { assert!(matches!(decoder.backend, Backend::Hardware { .. })); }
            save(pictures);
        }
        save(decoder.drain().unwrap());
        assert_eq!(count, packets.len());
    }
}
