//! VAG samples (`VAGp` files): 4-bit ADPCM in units of 16 bytes, 28 samples each.
//!
//! A unit: byte 0 holds the shift (low half) and the predictor (high half); byte 1 the flags (low
//! half: 1 end, 2 repeat, 4 loop start) and, in the files of the newer kind (version 0x20001 and
//! 0x30000, "HEVAG"), the predictor's upper bits; then 14 bytes of samples, the low half first.
//! Channels take turns unit by unit. Described in psx-spx ("CDROM File Audio Single Samples VAG",
//! "SPU ADPCM Samples", "CDROM XA Audio ADPCM Compression"); the code here is this project's own.

/// The waveform type of these samples in NGS2's formats.
pub const TYPE: u32 = 0x1C;
pub const UNIT: usize = 16;
pub const UNIT_SAMPLES: usize = 28;
const HEADER: usize = 48;

#[path = "ngs2_vag_table.rs"]
mod table;
pub use table::PREDICTORS;

/// The predictors of the older kind: the table's first (0, 60, 115/-52, 98/-55, 122/-60 in 1/64).
const OLDER: usize = 5;

/// The last four samples of a channel, the latest first.
pub type History = [i32; 4];

fn predictor(u: &[u8]) -> usize {
    (u[0] >> 4 | u[1] & 0xF0) as usize
}

/// One unit's samples, after `h`. A predictor outside the table gives silence (`parse` refuses
/// such a file; a title may still name samples no `parse` saw).
pub fn decode(u: &[u8; UNIT], h: &mut History) -> [i16; UNIT_SAMPLES] {
    let mut out = [0i16; UNIT_SAMPLES];
    let Some(w) = PREDICTORS.get(predictor(u)) else {
        *h = [0; 4];
        return out;
    };
    // (Shifts of 13 and more act as 9.)
    let shift = match u[0] & 15 {
        s @ 0..=12 => s,
        _ => 9,
    };
    for (k, o) in out.iter_mut().enumerate() {
        let n = u[2 + k / 2] >> (4 * (k & 1)) & 15;
        let e = ((n as u16) << 12) as i16 >> shift;
        let p: i32 = w.iter().zip(h.iter()).map(|(&a, &b)| a as i32 * b).sum();
        let s = (e as i32 + (p + 4096 >> 13)).clamp(i16::MIN as i32, i16::MAX as i32);
        *h = [s, h[0], h[1], h[2]];
        *o = s as i16;
    }
    out
}

/// What a `VAGp` file holds: its units are at `from`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct File {
    pub channels: u32,
    pub rate: u32,
    pub from: u32,
    /// Units of each channel up to the file's end mark.
    pub units: u32,
    /// The units played over and over, if any: begin and end.
    pub loops: Option<(u32, u32)>,
}

/// None where 32 bits do not hold the samples of `units` units a channel, or the place they end at.
fn fits(units: u32, channels: u32) -> Option<()> {
    units.checked_mul(UNIT_SAMPLES as u32)?;
    units.checked_mul(UNIT as u32 * channels)?.checked_add(HEADER as u32).map(|_| ())
}

/// None: not such a file, or its samples use a predictor its kind does not have.
pub fn parse(d: &[u8]) -> Option<File> {
    let word = |o: usize| Some(u32::from_be_bytes(d.get(o..o + 4)?.try_into().ok()?));
    if d.get(..4)? != b"VAGp" {
        return None;
    }
    let (version, size, rate) = (word(4)?, word(12)? as usize, word(16)?);
    // (Only these versions name their channels, and only with the bytes around them zero.)
    let channels = match (version, d.get(28..32)?) {
        (3 | 0x0002_0001 | 0x0003_0000, &[0, 0, 2, 0]) => 2usize,
        _ => 1,
    };
    let known = if matches!(version, 0x0002_0001 | 0x0003_0000) { PREDICTORS.len() } else { OLDER };
    let body = d.get(HEADER..)?;
    let body = &body[..size.min(body.len())];
    if rate == 0 || body.len() < UNIT * channels {
        return None;
    }
    let (mut units, mut start, mut loops) = (0u32, 0u32, None);
    for turn in body.chunks_exact(UNIT * channels) {
        let flags = turn[1] & 15;
        // (A file's filler after its sound is marked 7 too: predictor and shift 0, all its data
        // alike, 0x77 or 0, in every channel. Any other unit marked 7 is a loop of itself and plays.)
        let filler = |u: &[u8]| (u[0], u[1] & 0xF0) == (0, 0) && (u[2..] == [0x77; UNIT - 2] || u[2..] == [0; UNIT - 2]);
        if flags == 7 && units > 0 && turn.chunks_exact(UNIT).all(filler) {
            break;
        }
        if turn.chunks_exact(UNIT).any(|u| predictor(u) >= known) {
            return None;
        }
        if flags & 4 != 0 {
            start = units;
        }
        units += 1;
        if flags & 1 != 0 {
            loops = (flags & 2 != 0).then_some((start, units));
            break;
        }
    }
    // (The answer counts its samples and places in 32 bits.)
    fits(units, channels as u32)?;
    (units > 0).then_some(File { channels: channels as u32, rate, from: HEADER as u32, units, loops })
}

#[cfg(test)]
pub mod tests {
    use super::*;

    /// `s` in units of predictor `p`: each unit with the smallest shift its errors fit.
    pub fn encode(s: &[i16], p: usize, h: &mut History) -> Vec<u8> {
        let mut out = Vec::new();
        for part in s.chunks(UNIT_SAMPLES) {
            let best = (0..=12u8).map(|shift| {
                let mut u = [0u8; UNIT];
                (u[0], u[1]) = (shift | (p as u8) << 4, p as u8 & 0xF0);
                let (mut g, mut err) = (*h, 0i64);
                for k in 0..UNIT_SAMPLES {
                    let want = part.get(k).copied().unwrap_or(0) as i32;
                    let guess = PREDICTORS[p].iter().zip(g).map(|(&a, b)| a as i32 * b).sum::<i32>() + 4096 >> 13;
                    let step = 4096 >> shift;
                    let n = ((want - guess) as f32 / step as f32).round().clamp(-8.0, 7.0) as i32;
                    u[2 + k / 2] |= ((n & 15) as u8) << (4 * (k & 1));
                    let got = (guess + n * step).clamp(-32768, 32767);
                    g = [got, g[0], g[1], g[2]];
                    err += (got as i64 - want as i64).pow(2);
                }
                (err, u)
            }).min_by_key(|x| x.0).unwrap().1;
            decode(&best, h);
            out.extend_from_slice(&best);
        }
        out
    }

    pub fn file(version: u32, channels: u8, rate: u32, body: &[u8]) -> Vec<u8> {
        let mut d = vec![0u8; HEADER];
        d[..4].copy_from_slice(b"VAGp");
        d[4..8].copy_from_slice(&version.to_be_bytes());
        d[12..16].copy_from_slice(&(body.len() as u32).to_be_bytes());
        d[16..20].copy_from_slice(&rate.to_be_bytes());
        d[30] = channels;
        d.extend_from_slice(body);
        d
    }

    pub fn tone(n: usize, step: f32) -> Vec<i16> {
        (0..n).map(|i| ((i as f32 * step).sin() * 12_000.0) as i16).collect()
    }

    #[test]
    fn a_unit_without_prediction_is_its_halves_low_first() {
        let mut u = [0u8; UNIT];
        (u[0], u[2], u[15]) = (4, 0x8F, 0x71);
        let (mut h, mut g) = ([5, 6, 7, 8], [0; 4]);
        let s = decode(&u, &mut h);
        assert_eq!((s[0], s[1], s[2], s[26], s[27]), (-256, -2048, 0, 256, 1792));
        assert_eq!(h, [1792, 256, 0, 0]);
        // (A shift of 13 to 15 is one of 9.)
        u[0] = 14;
        assert_eq!(decode(&u, &mut g)[1], -64);
    }

    #[test]
    fn the_latest_sample_weighs_first() {
        let mut u = [0u8; UNIT];
        u[0] = 0x20;
        let s = decode(&u, &mut [1000, 500, 9, 9]);
        // (1000 * 115 - 500 * 52) / 64, rounded.
        assert_eq!(s[0], 1391);
    }

    /// Predictor 127 (1111 in byte 0, 0111 in byte 1), worked out by hand: the weights 5333, 2999,
    /// 775, -1132 on 1000, -2000, 3000, 500 give 1094000 in 1/8192 = 134; the first half-byte is 3,
    /// shift 2: 3072. The second is -1: -1024.
    #[test]
    fn a_unit_of_the_last_predictor_by_hand() {
        let mut u = [0u8; UNIT];
        (u[0], u[1], u[2]) = (0xF2, 0x70, 0xF3);
        let s = decode(&u, &mut [1000, -2000, 3000, 500]);
        assert_eq!((s[0], s[1]), (3206, 825));
    }

    /// The weights are in the right order and each in its place: what a predictor makes of the past
    /// dies away when nothing is added (with the order turned round 80 of them grow without end).
    #[test]
    fn every_predictor_dies_away() {
        for (p, w) in PREDICTORS.iter().enumerate() {
            let mut h = [1.0f64, 0.0, 0.0, 0.0];
            for _ in 0..4000 {
                let s = w.iter().zip(h).map(|(&a, b)| a as f64 * b).sum::<f64>() / 8192.0;
                h = [s, h[0], h[1], h[2]];
                assert!(s.abs() < 5.0, "predictor {p}");
            }
            assert!(h[0].abs() < 1e-3, "predictor {p}: {}", h[0]);
        }
    }

    /// A file of the newer kind may name all 128, one of the older kind the first five.
    #[test]
    fn the_kind_of_the_file_says_which_predictors_it_has() {
        let unit = |p: usize| { let mut u = [0u8; UNIT]; (u[0], u[1]) = ((p as u8) << 4, p as u8 & 0xF0); u };
        for (p, newer, older) in [(4, true, true), (5, true, false), (127, true, false), (128, false, false)] {
            let of = |version| parse(&file(version, 1, 48_000, &unit(p))).is_some();
            assert_eq!((of(0x0002_0001), of(0x0003_0000), of(0x20), of(3)), (newer, newer, older, older), "{p}");
        }
    }

    /// A title's own files, decoded to the end: `VAG_FILES` names a folder of them; beside each goes
    /// its sound as 16-bit samples. Says the length, the highest sample, how many stand at the
    /// limit and the largest step between two samples.
    #[test]
    #[ignore = "needs a title's VAG files (VAG_FILES)"]
    fn a_title_s_files_decode_to_their_end() {
        let mut files: Vec<_> = std::fs::read_dir(std::env::var("VAG_FILES").unwrap()).unwrap().map(|e| e.unwrap().path()).filter(|p| p.extension().is_some_and(|x| x == "vag")).collect();
        files.sort();
        assert!(!files.is_empty());
        for path in files {
            let d = std::fs::read(&path).unwrap();
            let f = parse(&d).unwrap_or_else(|| panic!("{path:?} is not read"));
            let n = f.channels as usize;
            let mut h = vec![[0; 4]; n];
            let mut out = vec![0i16; f.units as usize * UNIT_SAMPLES * n];
            for (k, u) in d[HEADER..].chunks_exact(UNIT).take(f.units as usize * n).enumerate() {
                for (i, s) in decode(u.try_into().unwrap(), &mut h[k % n]).into_iter().enumerate() {
                    out[(k / n * UNIT_SAMPLES + i) * n + k % n] = s;
                }
            }
            let peak = out.iter().map(|s| s.unsigned_abs()).max().unwrap();
            let full = out.iter().filter(|s| matches!(**s, i16::MIN | i16::MAX)).count();
            let step = (n..out.len()).map(|i| out[i].abs_diff(out[i - n])).max().unwrap_or(0);
            eprintln!("vag {}: {} bytes, {} channels, {} Hz, {} units = {:.2} s, loop {:?}; peak {peak}, {full} samples at the limit, largest step {step}", path.file_name().unwrap().to_string_lossy(), d.len(), n, f.rate, f.units, f.units as f64 * UNIT_SAMPLES as f64 / f.rate as f64, f.loops);
            std::fs::write(path.with_extension("s16"), out.iter().flat_map(|s| s.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
        }
    }

    #[test]
    fn every_predictor_follows_a_tone() {
        let s = tone(28 * 40, 0.09);
        for p in 0..OLDER {
            let d = encode(&s, p, &mut [0; 4]);
            let mut h = [0; 4];
            let got: Vec<i16> = d.chunks_exact(UNIT).flat_map(|u| decode(u.try_into().unwrap(), &mut h)).collect();
            let power = |f: &dyn Fn(usize) -> f64| (0..s.len()).map(|i| f(i).powi(2)).sum::<f64>();
            let snr = 10.0 * (power(&|i| s[i] as f64) / power(&|i| s[i] as f64 - got[i] as f64)).log10();
            assert!(snr > 20.0, "predictor {p}: {snr:.1} dB");
        }
    }

    #[test]
    fn the_file_ends_at_its_mark_and_names_its_loop() {
        let unit = |flags: u8| { let mut u = [0u8; UNIT]; u[1] = flags; u };
        let body = |f: &[u8]| f.iter().flat_map(|&x| unit(x)).collect::<Vec<u8>>();
        let at = |f: &[u8]| parse(&file(0x20, 0, 22_050, &body(f))).unwrap();
        assert_eq!(at(&[0, 0, 0]), File { channels: 1, rate: 22_050, from: 48, units: 3, loops: None });
        assert_eq!((at(&[0, 0, 1, 7]).units, at(&[0, 0, 7]).units), (3, 2));
        // A unit marked 7 that holds samples is a loop of itself, first or later; filler is not.
        let mut sound = unit(7);
        sound[9] = 0x31;
        let of = |units: &[[u8; UNIT]]| parse(&file(0x20, 0, 22_050, &units.concat())).unwrap();
        assert_eq!((of(&[sound]).units, of(&[sound]).loops), (1, Some((0, 1))));
        assert_eq!((of(&[unit(0), sound]).units, of(&[unit(0), sound]).loops), (2, Some((1, 2))));
        let mut filler = [0x77; UNIT];
        (filler[0], filler[1]) = (0, 7);
        assert_eq!((of(&[unit(0), filler]).units, of(&[unit(0), filler]).loops), (1, None));
        // The same data under another shift, or no errors under a predictor that carries the sound
        // on: samples.
        let mut quiet = filler;
        quiet[0] = 4;
        let mut ringing = [0; UNIT];
        (ringing[0], ringing[1]) = (1 << 4, 7);
        for u in [quiet, ringing] {
            assert_eq!((of(&[unit(0), u]).units, of(&[unit(0), u]).loops), (2, Some((1, 2))));
        }
        // (Of two channels one may be silent in it: then it plays.)
        let both = |right: [u8; UNIT]| parse(&file(0x0002_0001, 2, 48_000, &[unit(0), unit(0), unit(7), right].concat())).unwrap();
        assert_eq!((both(sound).units, both(sound).loops, both(unit(7)).units), (2, Some((1, 2)), 1));
        assert_eq!((at(&[0, 4, 2, 3, 0]).loops, at(&[0, 4, 2, 3, 0]).units), (Some((1, 4)), 4));
        // Two channels: the first one's marks count, and a turn is one unit of each.
        let two = parse(&file(0x0002_0001, 2, 48_000, &body(&[0, 0, 4, 4, 3, 3, 0, 0]))).unwrap();
        assert_eq!((two.channels, two.units, two.loops), (2, 3, Some((1, 3))));
        assert_eq!(parse(&file(0x20, 2, 48_000, &body(&[0, 0]))).unwrap().channels, 1, "an older file's byte 30 is something else");
    }

    #[test]
    fn what_cannot_be_decoded_or_is_cut_short_is_refused() {
        assert!(fits(153_391_689, 1).is_some() && fits(153_391_690, 1).is_none(), "samples past 32 bits");
        assert!(fits(134_217_726, 2).is_some() && fits(134_217_727, 2).is_none(), "a place past 32 bits");
        let mut u = [0u8; UNIT];
        (u[0], u[1]) = (0xF0, 0xF0);
        assert!(parse(&file(0x0002_0001, 1, 48_000, &u)).is_none(), "no such predictor");
        assert_eq!(decode(&u, &mut [9; 4]), [0; UNIT_SAMPLES]);
        let d = file(0x0002_0001, 2, 48_000, &[0; 96]);
        for n in 0..d.len() {
            assert!(parse(&d[..n]).is_none_or(|f| HEADER + f.units as usize * 2 * UNIT <= n), "{n}");
        }
        assert!(parse(&file(0x20, 0, 0, &[0; 16])).is_none(), "no rate");
    }
}
