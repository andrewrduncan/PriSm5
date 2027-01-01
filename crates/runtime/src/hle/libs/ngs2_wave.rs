//! `sceNgs2ParseWaveformData`: what a RIFF WAVE file in memory holds, as the title gives it to a
//! sampler: its format, where the samples stand, and the blocks to play.
//!
//! The answer's 232 bytes: {type, channels, rate, codec config, 2 frame words}, {data offset, data
//! bytes, loop begin, loop end, samples, unit bytes, samples a unit, units a frame, frame bytes,
//! samples a frame, samples to drop first, block count}, then four blocks of 40 bytes. Shown by a
//! title (it hands the format, the count at 68 and the blocks at 72 on to VoiceControl as they
//! are; the blocks are those of param 0x10000001); the words between them are in the order of
//! the older console's headers, which no title showed yet.

/// The answer in words.
pub const WORDS: usize = 58;
const BLOCKS: usize = 18;
const ATRAC9: u32 = 0x40;
/// The sub-format of ATRAC9 in an extensible WAVE header.
const ATRAC9_GUID: [u8; 16] = [0xD2, 0x42, 0xE1, 0x47, 0xBA, 0x36, 0x8D, 0x4D, 0x88, 0xFC, 0x61, 0x65, 0x4F, 0x8C, 0x83, 0x6C];

fn u16_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u16::from_le_bytes(d.get(o..o + 2)?.try_into().ok()?) as u32)
}

fn u32_at(d: &[u8], o: usize) -> Option<u32> {
    Some(u32::from_le_bytes(d.get(o..o + 4)?.try_into().ok()?))
}

/// The answer for a `VAGp` file (ngs2_vag.rs): whole units, a loop a block of its own.
fn parse_vag(d: &[u8]) -> Option<[u32; WORDS]> {
    use super::ngs2_vag::{self as vag, UNIT, UNIT_SAMPLES};
    let f = vag::parse(d)?;
    let (turn, samples) = (UNIT as u32 * f.channels, |units: u32| units * UNIT_SAMPLES as u32);
    let mut w = [0u32; WORDS];
    (w[0], w[1], w[2], w[6], w[7]) = (vag::TYPE, f.channels, f.rate, f.from, f.units * turn);
    w[10..17].copy_from_slice(&[samples(f.units), turn, UNIT_SAMPLES as u32, 1, turn, UNIT_SAMPLES as u32, 0]);
    let (begin, end) = f.loops.unwrap_or((0, 0));
    (w[8], w[9]) = (samples(begin), samples(end));
    for (a, b, repeats) in [(0, begin, 0), (begin, end, u32::MAX), (end, f.units, 0)].into_iter().filter(|(a, b, _)| a < b) {
        let k = w[17] as usize;
        block(&mut w, k, f.from + a * turn, (b - a) * turn, repeats, 0, samples(b - a));
        w[17] += 1;
    }
    Some(w)
}

/// The answer for the file `d`; None: neither a RIFF WAVE of integer or float samples or ATRAC9
/// nor a VAG file whose samples are decoded here.
pub fn parse(d: &[u8]) -> Option<[u32; WORDS]> {
    if d.get(..4)? == b"VAGp" {
        return parse_vag(d);
    }
    if d.get(..4)? != b"RIFF" || d.get(8..12)? != b"WAVE" {
        return None;
    }
    let (mut fmt, mut fact, mut smpl, mut data) = (None, None, None, None);
    let mut at = 12usize;
    while let Some(n) = u32_at(d, at + 4) {
        let (from, n) = (at + 8, n as usize);
        let body = &d[from..from.saturating_add(n).min(d.len())];
        match &d[at..at + 4] {
            b"fmt " => fmt = Some(body),
            b"fact" => fact = Some(body),
            b"smpl" => smpl = Some(body),
            // (A file cut short: the samples that are there.)
            b"data" => data = data.or(Some((from, body.len()))),
            _ => {}
        }
        at = from.checked_add(n)?.checked_add(n & 1)?;
    }
    let (fmt, (from, size)) = (fmt?, data?);
    let (tag, channels, rate, frame, bits) = (u16_at(fmt, 0)?, u16_at(fmt, 2)?, u32_at(fmt, 4)?, u16_at(fmt, 12)?, u16_at(fmt, 14)?);
    if channels == 0 || rate == 0 || frame == 0 {
        return None;
    }
    let (from, size) = (u32::try_from(from).ok()?, u32::try_from(size).ok()?);
    let guid = fmt.get(24..40);
    let mut w = [0u32; WORDS];
    w[1] = channels;
    w[2] = rate;
    w[6] = from;
    w[7] = size;
    if tag == 0xFFFE && guid == Some(&ATRAC9_GUID) {
        // A frame here is a superframe of 1, 2, 4 or 8 coded ones (bits 3 and 4 of the config's last byte).
        let (each, config) = (u16_at(fmt, 18)?, fmt.get(44..48)?);
        let units = 1u32 << (config[3] >> 3 & 3);
        let (samples, delay) = match fact {
            Some(f) => (u32_at(f, 0)?, u32_at(f, 8).or_else(|| u32_at(f, 4)).unwrap_or(0)),
            None => ((size / frame).saturating_mul(each), 0),
        };
        w[0] = ATRAC9;
        w[3] = u32::from_le_bytes(config.try_into().ok()?);
        w[10..17].copy_from_slice(&[samples, frame / units, each / units, units, frame, each, delay]);
        w[17] = 1;
        block(&mut w, 0, from, size, 0, delay, samples);
        return Some(w);
    }
    let kind = if tag == 0xFFFE { u32::from(guid?[0]) } else { tag };
    w[0] = match (kind, bits) {
        (1, 8) => 0x11,
        (1, 16) => 0x12,
        (1, 24) => 0x14,
        (1, 32) => 0x16,
        (3, 32) => 0x18,
        (3, 64) => 0x1A,
        _ => return None,
    };
    if frame != channels * bits / 8 {
        return None;
    }
    let samples = size / frame;
    // (The first loop of the sampler chunk: its end is the last sample played.)
    let (begin, end) = smpl
        .filter(|s| u32_at(s, 28).is_some_and(|n| n > 0))
        .and_then(|s| Some((u32_at(s, 44)?, u32_at(s, 48)?.checked_add(1)?.min(samples))))
        .filter(|(b, e)| b < e)
        .unwrap_or((0, 0));
    w[8] = begin;
    w[9] = end;
    w[10..17].copy_from_slice(&[samples, frame, 1, 1, frame, 1, 0]);
    let parts = if end == 0 { vec![(0, samples, 0)] } else { vec![(0, begin, 0), (begin, end, u32::MAX), (end, samples, 0)] };
    for (a, b, repeats) in parts.into_iter().filter(|(a, b, _)| a < b) {
        let k = w[17] as usize;
        block(&mut w, k, from + a * frame, (b - a) * frame, repeats, 0, b - a);
        w[17] += 1;
    }
    Some(w)
}

/// Block `k`: {u64 offset, u64 bytes, repeats, samples to drop first, samples, unused, u64 the title's}.
fn block(w: &mut [u32; WORDS], k: usize, at: u32, size: u32, repeats: u32, skip: u32, samples: u32) {
    w[BLOCKS + 10 * k..][..8].copy_from_slice(&[at, 0, size, 0, repeats, skip, samples, 0]);
}

/// For a `VAGp` file (big-endian words: version at 4, rate at 16; 16-byte units of samples from 48
/// on): its version, rate, and the highest predictor its units name. Above 4 it is not the kind
/// with five predictors. None: another kind of file.
pub fn vag(d: &[u8]) -> Option<(u32, u32, u8)> {
    let word = |o: usize| Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?));
    if d.get(..4)? != b"VAGp" {
        return None;
    }
    // (The predictor: the high half of byte 0, and above it that of byte 1, whose low half is the unit's flags.)
    let high = d.get(48..)?.chunks_exact(16).map(|u| u[0] >> 4 | u[1] & 0xF0).max().unwrap_or(0);
    Some((word(4)?, word(16)?, high))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(parts: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
        let mut d = b"RIFF\0\0\0\0WAVE".to_vec();
        for (name, body) in parts {
            d.extend_from_slice(*name);
            d.extend_from_slice(&(body.len() as u32).to_le_bytes());
            d.extend_from_slice(body);
            if body.len() % 2 == 1 { d.push(0); }
        }
        d
    }

    fn fmt(tag: u16, channels: u16, rate: u32, frame: u16, bits: u16) -> Vec<u8> {
        [&tag.to_le_bytes()[..], &channels.to_le_bytes(), &rate.to_le_bytes(), &(rate * frame as u32).to_le_bytes(), &frame.to_le_bytes(), &bits.to_le_bytes()].concat()
    }

    #[test]
    fn samples_are_one_block_from_their_offset() {
        // (An odd chunk before the data: its padding byte counts.)
        let d = wave(&[(b"fmt ", fmt(1, 2, 44_100, 4, 16)), (b"LIST", vec![1, 2, 3]), (b"data", vec![0; 40])]);
        let w = parse(&d).unwrap();
        assert_eq!(w[..4], [0x12, 2, 44_100, 0]);
        assert_eq!((w[6], w[7], w[10], w[17]), (d.len() as u32 - 40, 40, 10, 1));
        assert_eq!(w[18..26], [d.len() as u32 - 40, 0, 40, 0, 0, 0, 10, 0]);
        assert_eq!(w[28..], [0; 30], "no other block");
    }

    #[test]
    fn a_loop_is_a_block_of_its_own_that_repeats() {
        let mut s = vec![0u8; 60];
        s[28] = 1;
        s[44] = 2;
        s[48] = 7;
        let w = parse(&wave(&[(b"fmt ", fmt(3, 1, 48_000, 4, 32)), (b"smpl", s), (b"data", vec![0; 40])])).unwrap();
        let b = |k: usize| (w[18 + 10 * k] - w[6], w[20 + 10 * k], w[22 + 10 * k], w[24 + 10 * k]);
        assert_eq!((w[0], w[8], w[9], w[17]), (0x18, 2, 8, 3));
        assert_eq!((b(0), b(1), b(2)), ((0, 8, 0, 2), (8, 24, u32::MAX, 6), (32, 8, 0, 2)));
    }

    #[test]
    fn atrac9_keeps_its_config_and_its_delay() {
        let mut f = fmt(0xFFFE, 2, 48_000, 192, 0);
        f.extend_from_slice(&34u16.to_le_bytes());
        f.extend_from_slice(&1024u16.to_le_bytes());
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&ATRAC9_GUID);
        f.extend_from_slice(&[1, 0, 0, 0, 0xFE, 0x74, 0x0B, 0x10, 0, 0, 0, 0]);
        let fact = [5000u32, 256, 256].iter().flat_map(|v| v.to_le_bytes()).collect();
        let w = parse(&wave(&[(b"fmt ", f), (b"fact", fact), (b"data", vec![0; 192 * 6])])).unwrap();
        assert_eq!(w[..4], [0x40, 2, 48_000, 0x100B_74FE]);
        assert_eq!(w[10..18], [5000, 48, 256, 4, 192, 1024, 256, 1]);
        assert_eq!((w[20], w[23], w[24]), (192 * 6, 256, 5000));
    }

    #[test]
    fn a_vag_file_is_blocks_of_whole_units() {
        use super::super::ngs2_vag::tests::file;
        // Three turns of two channels, the second and third a loop.
        let mut body = [0u8; 96];
        (body[33], body[49], body[65], body[81]) = (4, 4, 3, 3);
        let w = parse(&file(0x0002_0001, 2, 44_100, &body)).unwrap();
        assert_eq!((&w[..4], w[6], w[7], w[8], w[9], w[10], w[17]), (&[0x1C, 2, 44_100, 0][..], 48, 96, 28, 84, 84, 2));
        assert_eq!((&w[18..26], &w[28..36]), (&[48, 0, 32, 0, 0, 0, 28, 0][..], &[80, 0, 64, 0, u32::MAX, 0, 56, 0][..]));
    }

    #[test]
    fn what_is_not_a_wave_or_cut_short_does_no_harm() {
        let d = wave(&[(b"fmt ", fmt(1, 1, 8_000, 1, 8)), (b"data", vec![0; 9])]);
        for n in 0..d.len() {
            let w = parse(&d[..n]);
            assert!(w.is_none_or(|w| w[10] as usize <= 9 && (w[6] + w[7]) as usize <= n), "{n}");
        }
        assert!(parse(b"VAGp\0\0\0\0WAVE").is_none());
        assert!(vag(b"VAGp\0\0\0\0WAVE").is_none() && vag(&d).is_none());
        let mut v = [b"VAGp".to_vec(), vec![0; 76]].concat();
        v[4..8].copy_from_slice(&[0, 2, 0, 1]);
        v[16..20].copy_from_slice(&48_000u32.to_be_bytes());
        (v[48], v[64], v[65]) = (0x4C, 0x3A, 0x17);
        assert_eq!(vag(&v), Some((0x0002_0001, 48_000, 0x13)));
        assert!(parse(&wave(&[(b"fmt ", fmt(1, 2, 8_000, 3, 16)), (b"data", vec![0; 9])])).is_none(), "the frame does not fit the channels");
        assert!(parse(&wave(&[(b"fmt ", fmt(0x11, 1, 8_000, 1, 4)), (b"data", vec![0; 9])])).is_none(), "ADPCM");
    }
}
