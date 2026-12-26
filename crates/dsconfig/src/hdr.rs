//! The HDR display values: whether a game is told the output is HDR, and the display's peak
//! brightness, full-screen brightness and black level, which a PS5 gives games from the player's
//! own HDR calibration (`sceSystemServiceGetHdrToneMapLuminance`). Until these settings PriSm5
//! always reported 1000, 1000 and 0 nits; those stay the defaults (issue #54: some games look
//! paler on a TV than on a PS5).
//!
//! The four are advanced settings ([`crate::advanced`]) kept in advanced.txt, the one place that
//! PriSm5 OS and the game's panel both read and write: the app lists them with the others, the
//! panel's rows and its calibration screen change the same lines (`Setting::choose_in` rewrites
//! only the setting's own line). They belong to the display, not to one game.
//!
//! The brightness values are steps evenly spaced in PQ (SMPTE ST 2084), not in nits: one step is
//! 1/255 of the PQ range, one code of the 8-bit test picture the calibration draws, so every step
//! is one the screen can show apart from the next. The grids are anchored at the defaults (1000
//! nits, 0 nits), which are exact; the ranges (400-4000, 100-1000, 0-0.1 nits) are ours, not a
//! standard, and end at the last whole step inside them.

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

/// The values from `lo` to `hi` nits in steps of `STEP` in PQ through `anchor` (the default),
/// those within half a step of the range.
pub fn grid(lo: f64, anchor: f64, hi: f64) -> Vec<f64> {
    let a = pq(anchor);
    let down = ((a - pq(lo)) / STEP + 0.5) as i64;
    let up = ((pq(hi) - a) / STEP + 0.5) as i64;
    (-down..=up).map(|k| nits(a + k as f64 * STEP)).collect()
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

/// The brightest a small highlight gets on the screen (the tone-map luminance's maximum, the HDR
/// metadata's peak).
pub static PEAK: Setting = Setting {
    id: "hdr_peak",
    name: "HDR peak brightness",
    about: "The brightest a small highlight gets on your screen. Calibrate HDR in the game's panel finds it. Only games that ask for it use it.",
    choices: PEAK_CHOICES,
    automatic: "1000",
    systems: ALL,
};

/// The brightest the whole screen gets at once (never above the peak: `Values::read`).
pub static FULL_SCREEN: Setting = Setting {
    id: "hdr_full_screen",
    name: "HDR full-screen brightness",
    about: "The brightest your screen gets when all of it is bright. It is never above the peak brightness. Only games that ask for it use it.",
    choices: FULL_CHOICES,
    automatic: "1000",
    systems: ALL,
};

/// The darkest the screen shows above black.
pub static BLACK: Setting = Setting {
    id: "hdr_black",
    name: "HDR black level",
    about: "The faintest grey your screen shows above black. Only games that ask for it use it.",
    choices: BLACK_CHOICES,
    automatic: "0",
    systems: ALL,
};

/// The four settings' values in force.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Values {
    /// HDR: Automatic (true) or Off.
    pub on: bool,
    /// Nits.
    pub peak: f32,
    /// Nits, never above `peak`.
    pub full_screen: f32,
    pub black: f32,
}

impl Default for Values {
    /// What PriSm5 reported before these settings: HDR on, 1000, 1000 and 0 nits.
    fn default() -> Self {
        Values { on: true, peak: 1000.0, full_screen: 1000.0, black: 0.0 }
    }
}

fn key_nits(s: &Setting, key: Option<&str>) -> f32 {
    key.unwrap_or(s.automatic).parse().unwrap_or_else(|_| s.automatic.parse().unwrap_or(0.0))
}

impl Values {
    /// The values in the advanced settings file `file`: the player's choices, else the defaults;
    /// the full-screen brightness held to the peak.
    pub fn read(file: &Path) -> Self {
        Values::from_keys(HDR.chosen_in(file), PEAK.chosen_in(file), FULL_SCREEN.chosen_in(file), BLACK.chosen_in(file))
    }

    /// The values of the four settings' keys (None: automatic).
    pub fn from_keys(hdr: Option<&str>, peak: Option<&str>, full: Option<&str>, black: Option<&str>) -> Self {
        let peak = key_nits(&PEAK, peak);
        Values { on: hdr != Some("off"), peak, full_screen: key_nits(&FULL_SCREEN, full).min(peak), black: key_nits(&BLACK, black) }
    }

    /// What `sceSystemServiceGetHdrToneMapLuminance` gives a game: [max full-screen, max peak,
    /// min], in nits (the SDK's order).
    pub fn tone_map(&self) -> [f32; 3] {
        [self.full_screen, self.peak, self.black]
    }

    /// The HDR10 metadata for the display (`Metadata`): the peak as the mastering display's
    /// maximum and the content's MaxCLL, the black level as its minimum (0.001 nits at least,
    /// the value sent before these settings), the frame average 400 nits (as before) or the
    /// full-screen brightness when that is lower.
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

impl Metadata {
    /// While the calibration screen is open: a 10,000-nit mastering display and content, so that
    /// a screen tone-maps nothing on account of the metadata and the test patches show as sent.
    pub fn calibration(min_luminance: f32) -> Self {
        Metadata { max_luminance: 10000.0, min_luminance, max_cll: 10000.0, max_fall: 10000.0 }
    }
}

/// The key of `s` (PEAK, FULL_SCREEN or BLACK) nearest to `nits` (in PQ).
pub fn nearest(s: &Setting, nits: f32) -> &'static str {
    let p = pq(nits as f64);
    s.choices.iter().min_by(|a, b| (pq(a.key.parse().unwrap_or(0.0)) - p).abs().total_cmp(&(pq(b.key.parse().unwrap_or(0.0)) - p).abs())).map_or(s.automatic, |c| c.key)
}

/// After the peak or full-screen brightness is chosen in `file`: a full-screen brightness above
/// the peak is brought down to it (the largest step not above it), so the file says what is in
/// force. True when it changed.
pub fn tidy(file: &Path) -> std::io::Result<bool> {
    let peak = key_nits(&PEAK, PEAK.chosen_in(file));
    let full = key_nits(&FULL_SCREEN, FULL_SCREEN.chosen_in(file));
    if full <= peak {
        return Ok(false);
    }
    let fit = FULL_SCREEN.choices.iter().rev().find(|c| c.key.parse::<f32>().is_ok_and(|n| n <= peak)).map_or(FULL_SCREEN.choices[0].key, |c| c.key);
    FULL_SCREEN.choose_in(file, if fit == FULL_SCREEN.automatic { None } else { Some(fit) })?;
    Ok(true)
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

/// Peak brightness's values (`grid`), in nits.
const PEAK_CHOICES: &[Choice] = &[
    c!("405"), c!("420"), c!("435"), c!("451"), c!("468"), c!("485"), c!("503"), c!("522"),
    c!("541"), c!("561"), c!("582"), c!("604"), c!("626"), c!("649"), c!("673"), c!("697"),
    c!("723"), c!("750"), c!("777"), c!("806"), c!("835"), c!("866"), c!("898"), c!("931"),
    c!("965"), c!("1000"), c!("1037"), c!("1075"), c!("1114"), c!("1155"), c!("1197"), c!("1241"),
    c!("1286"), c!("1333"), c!("1382"), c!("1433"), c!("1485"), c!("1539"), c!("1596"), c!("1654"),
    c!("1715"), c!("1778"), c!("1843"), c!("1910"), c!("1980"), c!("2053"), c!("2128"), c!("2206"),
    c!("2287"), c!("2371"), c!("2458"), c!("2548"), c!("2642"), c!("2739"), c!("2840"), c!("2945"),
    c!("3053"), c!("3166"), c!("3283"), c!("3404"), c!("3530"), c!("3660"), c!("3796"), c!("3936"),
];

/// Full-screen brightness's values (`grid`), in nits.
const FULL_CHOICES: &[Choice] = &[
    c!("101"), c!("105"), c!("109"), c!("113"), c!("118"), c!("122"), c!("127"), c!("132"),
    c!("137"), c!("142"), c!("148"), c!("154"), c!("160"), c!("166"), c!("172"), c!("179"),
    c!("186"), c!("193"), c!("200"), c!("208"), c!("216"), c!("224"), c!("233"), c!("241"),
    c!("251"), c!("260"), c!("270"), c!("280"), c!("291"), c!("302"), c!("313"), c!("325"),
    c!("337"), c!("349"), c!("362"), c!("376"), c!("390"), c!("405"), c!("420"), c!("435"),
    c!("451"), c!("468"), c!("485"), c!("503"), c!("522"), c!("541"), c!("561"), c!("582"),
    c!("604"), c!("626"), c!("649"), c!("673"), c!("697"), c!("723"), c!("750"), c!("777"),
    c!("806"), c!("835"), c!("866"), c!("898"), c!("931"), c!("965"), c!("1000"),
];

/// Black level's values (`grid`), in nits.
const BLACK_CHOICES: &[Choice] = &[
    c!("0"), c!("0.00043"), c!("0.00148"), c!("0.00313"), c!("0.0054"), c!("0.00834"), c!("0.012"),
    c!("0.01644"), c!("0.02171"), c!("0.02787"), c!("0.03498"), c!("0.04311"), c!("0.05233"),
    c!("0.06271"), c!("0.07432"), c!("0.08725"), c!("0.10156"),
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

    /// The tables are the grids: one 8-bit PQ code apart, through the defaults, in the ranges.
    #[test]
    fn steps_are_even_in_pq() {
        for (s, lo, d, hi) in [(&PEAK, 400.0, 1000.0, 4000.0), (&FULL_SCREEN, 100.0, 1000.0, 1000.0), (&BLACK, 0.0, 0.0, 0.1)] {
            let g = grid(lo, d, hi);
            assert_eq!(g.len(), s.choices.len(), "{}", s.id);
            for (c, v) in s.choices.iter().zip(&g) {
                let k: f64 = c.key.parse().unwrap();
                assert!((pq(k) - pq(*v)).abs() < STEP / 8.0, "{}: {} against {v}", s.id, c.key);
            }
            for w in s.choices.windows(2) {
                let (a, b) = (pq(w[0].key.parse().unwrap()), pq(w[1].key.parse().unwrap()));
                assert!((b - a - STEP).abs() < STEP / 4.0, "{}: {} to {}", s.id, w[0].key, w[1].key);
            }
            assert!(s.choices.iter().any(|c| c.key == s.automatic), "{}", s.id);
            let (first, last): (f64, f64) = (s.choices[0].key.parse().unwrap(), s.choices[s.choices.len() - 1].key.parse().unwrap());
            assert!(pq(first) >= pq(lo) - STEP / 2.0 && pq(last) <= pq(hi) + STEP / 2.0, "{}", s.id);
        }
    }

    /// The defaults are what was reported before: HDR on, [1000, 1000, 0] and the metadata
    /// 1000 / 0.001 / 1000 / 400.
    #[test]
    fn defaults_are_the_old_values() {
        let v = Values::from_keys(None, None, None, None);
        assert_eq!(v, Values::default());
        assert_eq!(v.tone_map(), [1000.0, 1000.0, 0.0]);
        assert_eq!(v.metadata(), Metadata { max_luminance: 1000.0, min_luminance: 0.001, max_cll: 1000.0, max_fall: 400.0 });
        let dir = std::env::temp_dir().join(format!("prism5-hdr-defaults-{}", std::process::id()));
        assert_eq!(Values::read(&dir.join("advanced.txt")), Values::default());
    }

    /// The full-screen brightness is never above the peak, read or kept.
    #[test]
    fn full_screen_never_above_peak() {
        let v = Values::from_keys(None, Some("420"), Some("1000"), None);
        assert_eq!((v.peak, v.full_screen), (420.0, 420.0));
        assert_eq!(v.tone_map(), [420.0, 420.0, 0.0]);
        assert!(v.metadata().max_fall <= v.full_screen);
        let v = Values::from_keys(Some("off"), Some("2000"), Some("200"), Some("0.0054"));
        assert_eq!((v.on, v.peak, v.full_screen, v.black), (false, 2000.0, 200.0, 0.0054));
        assert_eq!(v.metadata().max_fall, 200.0);
        let dir = std::env::temp_dir().join(format!("prism5-hdr-tidy-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let file = dir.join("advanced.txt");
        assert!(!tidy(&file).unwrap());
        PEAK.choose_in(&file, Some("420")).unwrap();
        assert!(tidy(&file).unwrap());
        assert_eq!(FULL_SCREEN.chosen_in(&file), Some("420"));
        assert!(!tidy(&file).unwrap());
        for p in PEAK.choices {
            for f in FULL_SCREEN.choices {
                let v = Values::from_keys(None, Some(p.key), Some(f.key), None);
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
        assert_eq!(nearest(&PEAK, 999_999.0), "3936");
        assert_eq!(nearest(&BLACK, 0.0), "0");
        assert_eq!(nearest(&FULL_SCREEN, 600.0), "604");
    }
}
