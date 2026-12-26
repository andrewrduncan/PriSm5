//! The HDR display values: whether a game is told the output is HDR, and the display's tone-map
//! luminances, which a PS5 gives games (`sceSystemServiceGetHdrToneMapLuminance`) from its own
//! HDR calibration: in the HDR Gaming Interest Group's terms (HGIG, "For a Better HDR Gaming
//! Experience", v1.1, July 2019) MaxTML (the brightest a 10% window keeps detail: the peak),
//! MaxFFTML (the same over the full frame) and MinTML (the darkest a 10% window keeps detail).
//!
//! **Defaults.** HGIG's for a display the console can't identify: MaxTML 1000, MaxFFTML 600,
//! MinTML 0 nits, not HGIG's 0.1: a game lifts its blacks to the black level, and 0.1 nits
//! washes out an OLED's true black (seen on an LG C2), while 0 on an LCD at worst merges its
//! darkest shades, and its calibration's third page finds its level. A console finds better start values in its database of display models; we
//! have none, and TVs often give nothing in their EDID (an LG C2's HDR block has its luminances
//! at 0, "not given"), so the calibration screen is how a player gets their display's values.
//! (PriSm5 reported 1000, 1000 and 0 before these settings.)
//!
//! **Store.** The four are advanced settings ([`crate::advanced`]) kept in advanced.txt, the one
//! place that PriSm5 OS and the game's panel both read and write: the app lists them with the
//! others, the panel's rows and its calibration screen change the same lines
//! (`Setting::choose_in` rewrites only the setting's own line). They belong to the display.
//!
//! **Steps.** Evenly spaced in PQ (SMPTE ST 2084), not in nits: one step is 1/255 of the PQ
//! range, one code of the 8-bit test picture the calibration draws. The grids are anchored at the
//! defaults (exact) and end exactly at the ranges' ends: HGIG's sliders span the PQ range, and
//! its display categories run from 600 to 10,000 nits peak and 0.1 to 0 nits black. 10,000 is
//! the PQ signal's limit, not a display's: the brightest TVs of 2025-26 measure about 5,400 nits
//! in a 10% window (Hisense 116UX, TCL QM9K), flagship OLEDs about 2,300, an LG C2 about 800.
//! So peak and full screen go from 100 nits to the HDR range maximum ([`RANGE`]: 1000 to
//! [`LIMIT`], 6000; 2000 by default), which the calibration's reference white and its metadata
//! follow too; the black level goes from 0 to 1 nit.

use crate::advanced::{Choice, Setting};
use std::path::Path;

/// The nits of a PQ value (0 to 1).
pub fn nits(pq: f64) -> f64 {
    let (m1, m2, c1, c2, c3) = (0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875);
    let p = pq.clamp(0.0, 1.0).powf(1.0 / m2);
    10000.0 * ((p - c1).max(0.0) / (c2 - c3 * p)).powf(1.0 / m1)
}

/// The PQ value (0 to 1) of `nits` (SMPTE ST 2084's inverse EOTF).
pub fn pq(nits: f64) -> f64 {
    let (m1, m2, c1, c2, c3) = (0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875);
    let y = (nits / 10000.0).clamp(0.0, 1.0).powf(m1);
    ((c1 + c2 * y) / (1.0 + c3 * y)).powf(m2)
}

/// The PQ code of `nits` at `bits` (10: HDR10's signal; 8: a BGRA8 picture's).
pub fn pq_code(nits: f64, bits: u32) -> u32 {
    (pq(nits) * ((1u32 << bits) - 1) as f64).round() as u32
}

/// One step of the brightness grids, in PQ: one code of an 8-bit picture.
pub const STEP: f64 = 1.0 / 255.0;

/// The values from `lo` to `hi` nits: `lo`, the steps of `STEP` in PQ through `anchor` (the
/// default) strictly between them, and `hi` (the steps next to the ends may be shorter).
pub fn grid(lo: f64, anchor: f64, hi: f64) -> Vec<f64> {
    let (a, l, h) = (pq(anchor), pq(lo), pq(hi));
    let first = -(((a - l) / STEP) as i64);
    let inner = (first..).map(|k| a + k as f64 * STEP).skip_while(|v| *v <= l + 1e-12).take_while(|v| *v < h - 1e-12);
    std::iter::once(lo).chain(inner.map(|v| if (v - a).abs() < 1e-12 { anchor } else { nits(v) })).chain(std::iter::once(hi)).collect()
}

macro_rules! c {
    ($k:literal) => {
        Choice { key: $k, label: concat!($k, " nits") }
    };
}

/// Every system's runtime reads them.
const ALL: &[&str] = &["windows", "linux", "macos"];

/// HDR: Automatic (the game is told the output is HDR while the screen shows HDR) or Off (always
/// SDR). (The PC settings' `HdrOutput` until 2026-12-25, Windows only: `legacy_off`.)
pub static HDR: Setting = Setting {
    id: "hdr",
    name: "HDR",
    about: "Automatic uses HDR while the screen is in HDR mode. Off always gives games a standard (SDR) picture.",
    choices: &[Choice { key: "auto", label: "When the screen shows HDR" }, Choice { key: "off", label: "Off" }],
    automatic: "auto",
    systems: ALL,
};

/// The HDR range maximum: the most the peak and full-screen brightness can be, and the
/// calibration's reference white. Its choices are steps of both (`PEAK_CHOICES`, `FULL_CHOICES`).
pub static RANGE: Setting = Setting {
    id: "hdr_range",
    name: "HDR range maximum",
    about: "The most the peak and full-screen brightness can be set to, and the calibration's brightest white. 2000 suits most TVs; the brightest reach about 5,400 nits.",
    choices: &[c!("1000"), c!("1500"), c!("2000"), c!("3000"), c!("4000"), c!("6000")],
    automatic: "2000",
    systems: ALL,
};

/// The brightest a small highlight gets on the screen (the tone-map luminance's maximum, the HDR
/// metadata's peak), never above the range maximum.
pub static PEAK: Setting = Setting {
    id: "hdr_peak",
    name: "HDR peak brightness",
    about: "The brightest a small highlight gets on your screen (HGIG's MaxTML). Calibrate HDR in the game's panel finds it. Only games that ask for it use it.",
    choices: PEAK_CHOICES,
    automatic: "1000",
    systems: ALL,
};

/// The brightest the whole screen gets at once (never above the peak: `Values::read`).
pub static FULL_SCREEN: Setting = Setting {
    id: "hdr_full_screen",
    name: "HDR full-screen brightness",
    about: "The brightest your screen gets when all of it is bright (HGIG's MaxFFTML), never above the peak brightness. Calibrate HDR finds it. Only games that ask for it use it.",
    choices: FULL_CHOICES,
    automatic: "600",
    systems: ALL,
};

/// The darkest the screen shows above black.
pub static BLACK: Setting = Setting {
    id: "hdr_black",
    name: "HDR black level",
    about: "The darkest grey your screen still tells apart from black (HGIG's MinTML). Calibrate HDR finds it. Only games that ask for it use it.",
    choices: BLACK_CHOICES,
    automatic: "0",
    systems: ALL,
};

/// The five settings' values in force.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values {
    /// HDR: Automatic (true) or Off.
    pub on: bool,
    /// The range maximum, nits.
    pub range: f32,
    /// Nits, never above `range`.
    pub peak: f32,
    /// Nits, never above `peak`.
    pub full_screen: f32,
    pub black: f32,
}

impl Default for Values {
    /// HGIG's defaults for a display not identified: HDR on, MaxTML 1000, MaxFFTML 600, MinTML
    /// 0 nits (HGIG's 0.1 washes out an OLED's black); the range up to 2000.
    fn default() -> Self {
        Values { on: true, range: 2000.0, peak: 1000.0, full_screen: 600.0, black: 0.0 }
    }
}

fn key_nits(s: &Setting, key: Option<&str>) -> f32 {
    key.unwrap_or(s.automatic).parse().unwrap_or_else(|_| s.automatic.parse().unwrap_or(0.0))
}

impl Values {
    /// The values in the advanced settings file `file`: the player's choices, else the defaults;
    /// the full-screen brightness held to the peak.
    pub fn read(file: &Path) -> Self {
        Values::from_keys(HDR.chosen_in(file), RANGE.chosen_in(file), PEAK.chosen_in(file), FULL_SCREEN.chosen_in(file), BLACK.chosen_in(file))
    }

    /// The values of the five settings' keys (None: automatic): the peak held to the range
    /// maximum, the full-screen brightness to the peak.
    pub fn from_keys(hdr: Option<&str>, range: Option<&str>, peak: Option<&str>, full: Option<&str>, black: Option<&str>) -> Self {
        let range = key_nits(&RANGE, range);
        let peak = key_nits(&PEAK, peak).min(range);
        Values { on: hdr != Some("off"), range, peak, full_screen: key_nits(&FULL_SCREEN, full).min(peak), black: key_nits(&BLACK, black) }
    }

    /// What `sceSystemServiceGetHdrToneMapLuminance` gives a game: [max full-screen, max peak,
    /// min], in nits (the SDK's order).
    pub fn tone_map(&self) -> [f32; 3] {
        [self.full_screen, self.peak, self.black]
    }

    /// The HDR10 metadata for the display (`Metadata`): the peak as the mastering display's
    /// maximum and the content's MaxCLL, the black level as its minimum (0.001 nits at least),
    /// the frame average 400 nits (the value sent before these settings) or the full-screen
    /// brightness when that is lower.
    pub fn metadata(&self) -> Metadata {
        Metadata { max_luminance: self.peak, min_luminance: self.black.max(0.001), max_cll: self.peak, max_fall: self.full_screen.min(400.0) }
    }
}

/// HDR10 static metadata's luminances (SMPTE ST 2086 and CTA-861.3), in nits.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Metadata {
    pub max_luminance: f32,
    pub min_luminance: f32,
    pub max_cll: f32,
    pub max_fall: f32,
}

/// The brightest the HDR range maximum ([`RANGE`]) can be: 6000 nits.
pub const LIMIT: f64 = 6000.0;

impl Metadata {
    /// While the calibration screen is open: a mastering display and content as bright as the
    /// HDR range maximum `top` (the calibration's reference white), so that a screen tone-maps
    /// nothing on account of the metadata and the test patches show as sent.
    pub fn calibration(min_luminance: f32, top: f32) -> Self {
        Metadata { max_luminance: top, min_luminance, max_cll: top, max_fall: top }
    }
}

/// The key of `s` (PEAK, FULL_SCREEN or BLACK) nearest to `nits` (in PQ).
pub fn nearest(s: &Setting, nits: f32) -> &'static str {
    let p = pq(nits as f64);
    s.choices.iter().min_by(|a, b| (pq(a.key.parse().unwrap_or(0.0)) - p).abs().total_cmp(&(pq(b.key.parse().unwrap_or(0.0)) - p).abs())).map_or(s.automatic, |c| c.key)
}

/// How many of `s`'s choices may be chosen under the range maximum `range`: the peak's and the
/// full screen's up to it (it is one of their steps), all of another's.
pub fn allowed(s: &Setting, range: f32) -> usize {
    if s.id != PEAK.id && s.id != FULL_SCREEN.id {
        return s.choices.len();
    }
    s.choices.iter().take_while(|c| c.key.parse::<f32>().is_ok_and(|n| n <= range)).count().max(1)
}

/// After the range maximum, peak or full-screen brightness is chosen in `file`: a peak above the
/// range and a full-screen brightness above the peak are brought down to it (the largest step
/// not above it), so the file says what is in force. True when one changed.
pub fn tidy(file: &Path) -> std::io::Result<bool> {
    let range = key_nits(&RANGE, RANGE.chosen_in(file));
    let mut changed = false;
    let mut hold = |s: &Setting, most: f32| -> std::io::Result<f32> {
        let now = key_nits(s, s.chosen_in(file));
        if now <= most {
            return Ok(now);
        }
        let fit = s.choices.iter().rev().find(|c| c.key.parse::<f32>().is_ok_and(|n| n <= most)).map_or(s.choices[0].key, |c| c.key);
        s.choose_in(file, if fit == s.automatic { None } else { Some(fit) })?;
        changed = true;
        Ok(fit.parse().unwrap_or(most))
    };
    let peak = hold(&PEAK, range)?;
    hold(&FULL_SCREEN, peak)?;
    Ok(changed)
}

/// The PC settings' HDR Off of before (`Setting_PC_HdrOutput 1` in pcsettings.txt, Windows),
/// taken over once: true when `pcsettings` holds it and `file` has no HDR choice yet, which is
/// then made Off.
pub fn legacy_off(pcsettings: &str, file: &Path) -> std::io::Result<bool> {
    let off = pcsettings.lines().filter_map(|l| l.split_once('=')).any(|(k, v)| k.trim() == "Setting_PC_HdrOutput" && v.trim() == "1");
    if !off || HDR.chosen_in(file).is_some() {
        return Ok(false);
    }
    HDR.choose_in(file, Some("off"))?;
    Ok(true)
}

/// Peak brightness (MaxTML)'s values (`grid`) (the range maxima, `RANGE`'s choices, in place of their nearest steps), in nits: 114.
const PEAK_CHOICES: &[Choice] = &[
    c!("100"), c!("101"), c!("105"), c!("109"), c!("113"), c!("118"), c!("122"), c!("127"),
    c!("132"), c!("137"), c!("142"), c!("148"), c!("154"), c!("160"), c!("166"), c!("172"),
    c!("179"), c!("186"), c!("193"), c!("200"), c!("208"), c!("216"), c!("224"), c!("233"),
    c!("241"), c!("251"), c!("260"), c!("270"), c!("280"), c!("291"), c!("302"), c!("313"),
    c!("325"), c!("337"), c!("349"), c!("362"), c!("376"), c!("390"), c!("405"), c!("420"),
    c!("435"), c!("451"), c!("468"), c!("485"), c!("503"), c!("522"), c!("541"), c!("561"),
    c!("582"), c!("604"), c!("626"), c!("649"), c!("673"), c!("697"), c!("723"), c!("750"),
    c!("777"), c!("806"), c!("835"), c!("866"), c!("898"), c!("931"), c!("965"), c!("1000"),
    c!("1037"), c!("1075"), c!("1114"), c!("1155"), c!("1197"), c!("1241"), c!("1286"), c!("1333"),
    c!("1382"), c!("1433"), c!("1500"), c!("1539"), c!("1596"), c!("1654"), c!("1715"), c!("1778"),
    c!("1843"), c!("1910"), c!("2000"), c!("2053"), c!("2128"), c!("2206"), c!("2287"), c!("2371"),
    c!("2458"), c!("2548"), c!("2642"), c!("2739"), c!("2840"), c!("2945"), c!("3000"), c!("3166"),
    c!("3283"), c!("3404"), c!("3530"), c!("3660"), c!("3796"), c!("4000"), c!("4082"), c!("4234"),
    c!("4391"), c!("4554"), c!("4724"), c!("4900"), c!("5082"), c!("5272"), c!("5469"), c!("5674"),
    c!("5886"), c!("6000"),
];

/// Full-screen brightness (MaxFFTML)'s values (`grid`) (the range maxima, `RANGE`'s choices, in place of their nearest steps), in nits: 113.
const FULL_CHOICES: &[Choice] = &[
    c!("100"), c!("104"), c!("108"), c!("112"), c!("117"), c!("121"), c!("126"), c!("131"),
    c!("136"), c!("142"), c!("147"), c!("153"), c!("159"), c!("165"), c!("171"), c!("178"),
    c!("185"), c!("192"), c!("199"), c!("207"), c!("215"), c!("223"), c!("231"), c!("240"),
    c!("249"), c!("259"), c!("268"), c!("278"), c!("289"), c!("300"), c!("311"), c!("323"),
    c!("335"), c!("347"), c!("360"), c!("374"), c!("388"), c!("402"), c!("417"), c!("433"),
    c!("449"), c!("465"), c!("483"), c!("500"), c!("519"), c!("538"), c!("558"), c!("579"),
    c!("600"), c!("622"), c!("645"), c!("669"), c!("693"), c!("719"), c!("745"), c!("773"),
    c!("801"), c!("830"), c!("861"), c!("892"), c!("925"), c!("959"), c!("1000"), c!("1031"),
    c!("1068"), c!("1107"), c!("1148"), c!("1190"), c!("1234"), c!("1279"), c!("1326"), c!("1374"),
    c!("1424"), c!("1500"), c!("1530"), c!("1587"), c!("1645"), c!("1705"), c!("1767"), c!("1832"),
    c!("1899"), c!("2000"), c!("2041"), c!("2116"), c!("2193"), c!("2274"), c!("2357"), c!("2444"),
    c!("2534"), c!("2627"), c!("2723"), c!("2824"), c!("2928"), c!("3000"), c!("3148"), c!("3264"),
    c!("3384"), c!("3509"), c!("3639"), c!("3774"), c!("3913"), c!("4000"), c!("4209"), c!("4365"),
    c!("4528"), c!("4696"), c!("4871"), c!("5053"), c!("5241"), c!("5437"), c!("5640"), c!("5851"),
    c!("6000"),
];

/// Black level (MinTML)'s values (`grid`), in nits: 40.
const BLACK_CHOICES: &[Choice] = &[
    c!("0"), c!("0.00036"), c!("0.00135"), c!("0.00293"), c!("0.00513"), c!("0.008"), c!("0.01159"),
    c!("0.01594"), c!("0.02112"), c!("0.02718"), c!("0.03419"), c!("0.04222"), c!("0.05132"),
    c!("0.06157"), c!("0.07305"), c!("0.08583"), c!("0.1"), c!("0.11563"), c!("0.13282"),
    c!("0.15165"), c!("0.17223"), c!("0.19464"), c!("0.21899"), c!("0.24539"), c!("0.27395"),
    c!("0.30479"), c!("0.33801"), c!("0.37376"), c!("0.41215"), c!("0.45333"), c!("0.49743"),
    c!("0.54459"), c!("0.59498"), c!("0.64874"), c!("0.70603"), c!("0.76704"), c!("0.83193"),
    c!("0.90088"), c!("0.97409"), c!("1"),
];

#[cfg(test)]
mod tests {
    use super::*;

    /// The PQ codes of the brief's check values, at 10 bits.
    #[test]
    fn pq_codes() {
        for (n, code) in [(0.005, 15), (0.1, 64), (100.0, 520), (203.0, 594), (400.0, 668), (1000.0, 769), (4000.0, 923), (10000.0, 1023)] {
            assert_eq!(pq_code(n, 10), code, "{n} nits");
        }
        assert_eq!(pq_code(0.0, 8), 0);
        assert_eq!(pq_code(10000.0, 8), 255);
        for n in [0.001, 0.1, 100.0, 1000.0, 4000.0] {
            assert!((nits(pq(n)) - n).abs() < n * 1e-6, "{n}");
        }
    }

    /// The tables are the grids: one 8-bit PQ code apart between their ends, through the
    /// defaults (exact), from the range's start to its end (exact).
    #[test]
    fn steps_are_even_in_pq() {
        for (s, lo, d, hi) in [(&PEAK, 100.0, 1000.0, LIMIT), (&FULL_SCREEN, 100.0, 600.0, LIMIT), (&BLACK, 0.0, 0.1, 1.0)] {
            let g = grid(lo, d, hi);
            assert_eq!(g.len(), s.choices.len(), "{}", s.id);
            let keys: Vec<f64> = s.choices.iter().map(|c| c.key.parse().unwrap()).collect();
            for (k, v) in keys.iter().zip(&g) {
                assert!((pq(*k) - pq(*v)).abs() < STEP / 8.0 || RANGE.choices.iter().any(|c| c.key.parse::<f64>() == Ok(*k)), "{}: {k} against {v}", s.id);
            }
            assert_eq!((keys[0], keys[keys.len() - 1]), (lo, hi), "{}", s.id);
            for w in keys.windows(2) {
                let d = pq(w[1]) - pq(w[0]);
                assert!(d > 0.0 && d < STEP * 1.6, "{}: {} to {}", s.id, w[0], w[1]);
            }
            // (Between the ends one step apart; next to a range maximum, which replaces its
            // nearest step, within about half a step of that.)
            let ranges: Vec<f64> = RANGE.choices.iter().map(|c| c.key.parse().unwrap()).collect();
            for w in keys[1..keys.len() - 1].windows(2) {
                let off = if s.id != BLACK.id && (ranges.contains(&w[0]) || ranges.contains(&w[1])) { STEP * 0.6 } else { STEP / 4.0 };
                assert!((pq(w[1]) - pq(w[0]) - STEP).abs() <= off, "{}: {} to {}", s.id, w[0], w[1]);
            }
            if s.id != BLACK.id {
                for r in &ranges {
                    assert!(keys.contains(r), "{}: no {r}", s.id);
                }
            }
            assert!(s.choices.iter().any(|c| c.key == s.automatic), "{}", s.id);
        }
    }

    /// The defaults are HGIG's for a display not identified, MaxTML 1000 and MaxFFTML 600, with
    /// a black of 0; the metadata a 1000-nit peak, 0.001-nit minimum and 400-nit frame average.
    #[test]
    fn defaults() {
        let v = Values::from_keys(None, None, None, None, None);
        assert_eq!(v, Values::default());
        assert_eq!(v.tone_map(), [600.0, 1000.0, 0.0]);
        assert_eq!(v.metadata(), Metadata { max_luminance: 1000.0, min_luminance: 0.001, max_cll: 1000.0, max_fall: 400.0 });
        let dir = std::env::temp_dir().join(format!("prism5-hdr-defaults-{}", std::process::id()));
        assert_eq!(Values::read(&dir.join("advanced.txt")), Values::default());
    }

    /// The full-screen brightness is never above the peak, read or kept.
    #[test]
    fn full_screen_never_above_peak() {
        let v = Values::from_keys(None, None, Some("420"), Some("1000"), None);
        assert_eq!((v.peak, v.full_screen), (420.0, 420.0));
        assert_eq!(v.tone_map(), [420.0, 420.0, 0.0]);
        assert!(v.metadata().max_fall <= v.full_screen);
        let v = Values::from_keys(Some("off"), None, Some("2000"), Some("200"), Some("0.0054"));
        assert_eq!((v.on, v.peak, v.full_screen, v.black), (false, 2000.0, 200.0, 0.0054));
        assert_eq!(v.metadata().max_fall, 200.0);
        let dir = std::env::temp_dir().join(format!("prism5-hdr-tidy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("advanced.txt");
        assert!(!tidy(&file).unwrap());
        PEAK.choose_in(&file, Some("420")).unwrap();
        assert!(tidy(&file).unwrap());
        assert_eq!(FULL_SCREEN.chosen_in(&file), Some("417"));
        assert!(!tidy(&file).unwrap());
        // The range maximum holds the peak, and through it the full screen.
        PEAK.choose_in(&file, Some("3000")).unwrap();
        FULL_SCREEN.choose_in(&file, Some("3000")).unwrap();
        assert_eq!(Values::read(&file).peak, 2000.0);
        assert!(tidy(&file).unwrap());
        assert_eq!((PEAK.chosen_in(&file), FULL_SCREEN.chosen_in(&file)), (Some("2000"), Some("2000")));
        RANGE.choose_in(&file, Some("1000")).unwrap();
        assert!(tidy(&file).unwrap());
        assert_eq!((PEAK.chosen_in(&file), FULL_SCREEN.chosen_in(&file)), (None, Some("1000")));
        assert_eq!(allowed(&PEAK, 1000.0), PEAK.choices.iter().position(|c| c.key == "1000").unwrap() + 1);
        assert_eq!(allowed(&PEAK, 6000.0), PEAK.choices.len());
        assert_eq!(allowed(&BLACK, 1000.0), BLACK.choices.len());
        for p in PEAK.choices {
            for f in FULL_SCREEN.choices {
                let v = Values::from_keys(None, Some("6000"), Some(p.key), Some(f.key), None);
                assert!(v.full_screen <= v.peak, "{} {}", p.key, f.key);
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The PC settings' HDR Off carries over once, and never over a choice made since.
    #[test]
    fn legacy_hdr_off_carries_over() {
        let dir = std::env::temp_dir().join(format!("prism5-hdr-legacy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("advanced.txt");
        assert!(!legacy_off("Setting_PC_HdrOutput = 0\n", &file).unwrap());
        assert!(legacy_off("Setting_PC_Sharpness = 2\nSetting_PC_HdrOutput = 1\n", &file).unwrap());
        assert_eq!(HDR.chosen_in(&file), Some("off"));
        HDR.choose_in(&file, None).unwrap();
        HDR.choose_in(&file, Some("auto")).unwrap();
        assert!(!legacy_off("Setting_PC_HdrOutput = 1\n", &file).unwrap());
        assert!(Values::read(&file).on);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn nearest_step() {
        assert_eq!(nearest(&PEAK, 1000.0), "1000");
        assert_eq!(nearest(&PEAK, 999_999.0), "6000");
        assert_eq!(nearest(&BLACK, 0.0), "0");
        assert_eq!(nearest(&BLACK, 0.1), "0.1");
        assert_eq!(nearest(&FULL_SCREEN, 600.0), "600");
    }
}
