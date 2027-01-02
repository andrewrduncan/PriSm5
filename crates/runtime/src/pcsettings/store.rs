//! The port's settings values: each setting's definition (`Def`: name, kind, default, and for
//! some a live value read from or kept elsewhere), the values set, kept in
//! local-data/pcsettings.txt. Our layer reads them (`value`), the window's Settings and the setup
//! app set them (`set_value`, `set_by_name`). (Until 2026-12-10 the store also answered the
//! title's own settings lookups for the PC tab the port built into its SETTINGS screen.)

use parking_lot::Mutex;
use std::collections::HashMap;
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Int,
    Float,
}

/// A PC setting: its key name, kind and default (the value's 32 bits).
#[derive(Clone, Debug)]
pub struct Def {
    pub name: String,
    pub kind: Kind,
    pub default: u32,
    /// A row that shows the achievements (answered live from them, never stored).
    pub live: Option<Live>,
}

/// What a live row shows.
#[derive(Clone, Copy, Debug)]
pub enum Live {
    /// The audio device (0: the system's default, k: `audio::output_devices()[k - 1]`; the
    /// choice kept as its endpoint id in local-data/audio-device.txt).
    AudioDevice,
    /// The display choices (`crate::display`): 0 the monitor, 2 the refresh rate (kept in
    /// local-data/display.txt; 1, the fullscreen resolution, is gone).
    Display(u8),
    /// Anti-Aliasing: the menu shows the session list's index of the code kept
    /// (`super::aa_list`); a change keeps the code.
    AntiAliasing,
}

struct Store {
    path: Option<PathBuf>,
    defs: HashMap<u32, Def>,
    values: HashMap<u32, u32>,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

fn fmt(kind: Kind, bits: u32) -> String {
    match kind {
        Kind::Int => (bits as i32).to_string(),
        Kind::Float => {
            let t = format!("{:.4}", f32::from_bits(bits));
            t.trim_end_matches('0').trim_end_matches('.').to_string()
        }
    }
}

fn parse(kind: Kind, s: &str) -> Option<u32> {
    match kind {
        Kind::Int => match s {
            "true" | "on" => Some(1),
            "false" | "off" => Some(0),
            _ => s.parse::<i32>().ok().map(|v| v as u32),
        },
        Kind::Float => s.parse::<f32>().ok().filter(|v| v.is_finite()).map(f32::to_bits),
    }
}

/// Settings an older pcsettings.txt may still hold that are gone: read past without a warning.
/// (HdrOutput: an advanced setting since 2026-12-25, `crate::hdr`, which carried its Off over.)
const RETIRED: &[&str] = &["Setting_PC_MouseSensitivity", "Setting_PC_InvertMouseY", "Setting_PC_HdrOutput"];

/// Settings no longer offered (2027-01-01: the render size, the upscaler and its mode, gone from
/// PriSm5 OS and the panel; frame generation, the aspect ratio and the menu and HUD size, which
/// neither of them shows either): a value kept for them by an older version is not read, so every
/// game starts at its own; nobody is held to a choice they can no longer see. They are still
/// settings: the control channel (`pcset`) and a title's pack set them.
pub const SET_ASIDE: &[&str] = &[
    "Setting_PC_RenderScale",
    "Setting_PC_AntiAliasing",
    "Setting_PC_UpscaleMode",
    "Setting_PC_FrameGeneration",
    "Setting_PC_AspectRatio",
    "Setting_PC_UiSize",
];

/// Loads the values (`name = value` lines; unknown names and bad values are logged and left
/// out) for these definitions.
pub fn init(path: PathBuf, defs: Vec<Def>) {
    let by_name: HashMap<String, (u32, Kind)> = defs.iter().map(|d| (d.name.clone(), (super::setting_hash(&d.name), d.kind))).collect();
    let values = read_values(&std::fs::read_to_string(&path).unwrap_or_default(), &by_name, &path);
    let n = values.len();
    let defs: HashMap<u32, Def> = defs.into_iter().map(|d| (super::setting_hash(&d.name), d)).collect();
    crate::info!("pc settings: {} settings, {n} set in {}", defs.len(), path.display());
    *STORE.lock() = Some(Store { path: Some(path), defs, values });
}

/// The values `text` (pcsettings.txt, at `path`) holds for the settings `by_name`: unknown names,
/// bad values and the settings set aside (`SET_ASIDE`) left out, renamed ones carried over.
fn read_values(text: &str, by_name: &HashMap<String, (u32, Kind)>, path: &std::path::Path) -> HashMap<u32, u32> {
    let mut values = HashMap::new();
    // Renamed settings: their values carried over unless the new name is set too.
    let mut carried: Vec<(u32, u32)> = Vec::new();
    for line in text.lines().map(str::trim).filter(|l| !l.is_empty() && !l.starts_with('#')) {
        let Some((k, v)) = line.split_once('=') else { continue };
        // Sharpening (until 2026-11-14 an amount 0..1): the Sharpness option nearest to it.
        if k.trim() == "Setting_PC_Sharpening" && by_name.contains_key("Setting_PC_Sharpness") {
            if let Some(x) = v.trim().parse::<f32>().ok().filter(|x| x.is_finite()) {
                let i = super::SHARPNESS.iter().enumerate().min_by(|a, b| (a.1 - x).abs().total_cmp(&(b.1 - x).abs())).map_or(0, |(i, _)| i as u32);
                carried.push((super::setting_hash("Setting_PC_Sharpness"), i));
                crate::info!("pc settings: Sharpening {x} carried over as Sharpness option {i}");
            }
            continue;
        }
        if SET_ASIDE.contains(&k.trim()) {
            crate::info!("pc settings: {}: {} is no longer offered; the value kept for it is not used", path.display(), k.trim());
            continue;
        }
        match by_name.get(k.trim()) {
            Some(&(h, kind)) => match parse(kind, v.trim()) {
                Some(bits) => {
                    values.insert(h, bits);
                }
                None => crate::warn!("pc settings: {}: bad value '{}' for {k}", path.display(), v.trim()),
            },
            // (Settings the port no longer has, mouse look's since 2026-12-11: left out.)
            None if RETIRED.contains(&k.trim()) => crate::info!("pc settings: {}: '{}' is no longer a setting; ignored", path.display(), k.trim()),
            None => crate::warn!("pc settings: {}: unknown setting '{}'", path.display(), k.trim()),
        }
    }
    for (h, v) in carried {
        values.entry(h).or_insert(v);
    }
    values
}

/// Safe mode's store (the launcher's, for one start): every setting at its default but those in
/// `set`, nothing read from or written to the settings file.
pub fn init_session(defs: Vec<Def>, set: &[(&str, u32)]) {
    let values: HashMap<u32, u32> = set.iter().map(|(n, v)| (super::setting_hash(n), *v)).collect();
    let defs: HashMap<u32, Def> = defs.into_iter().map(|d| (super::setting_hash(&d.name), d)).collect();
    crate::info!("pc settings: safe mode: {} settings at their defaults for this session ({} set), the settings file left as it is", defs.len(), values.len());
    *STORE.lock() = Some(Store { path: None, defs, values });
}

/// The value of a PC key (its default when unset); `None` for other keys.
pub fn get(hash: u32) -> Option<u32> {
    let g = STORE.lock();
    let s = g.as_ref()?;
    let d = s.defs.get(&hash)?;
    match d.live {
        Some(Live::AudioDevice) => {
            let id = crate::audio::output_device();
            return Some(id.and_then(|id| crate::audio::output_devices().iter().position(|d| d.0 == id)).map(|k| k as u32 + 1).unwrap_or(0));
        }
        Some(Live::AntiAliasing) => {
            let code = s.values.get(&hash).copied().unwrap_or(d.default);
            drop(g);
            return Some(super::aa_list().iter().position(|(c, _)| *c == code).unwrap_or(0) as u32);
        }
        Some(Live::Display(k)) => {
            return Some(match k {
                0 => crate::display::monitor_index(),
                _ => crate::display::refresh_index(),
            });
        }
        None => {}
    }
    Some(s.values.get(&hash).copied().unwrap_or(d.default))
}

/// The value kept for a PC setting (its code, not what a live row shows).
pub fn raw_value(name: &str) -> Option<u32> {
    let hash = super::setting_hash(name);
    let g = STORE.lock();
    let s = g.as_ref()?;
    let d = s.defs.get(&hash)?;
    Some(s.values.get(&hash).copied().unwrap_or(d.default))
}

/// The value of a PC setting by name.
pub fn value(name: &str) -> Option<u32> {
    get(super::setting_hash(name))
}

/// Sets a PC setting by name (as the menu does: kept in pcsettings.txt); false when unknown.
pub fn set_value(name: &str, bits: u32) -> bool {
    set(super::setting_hash(name), bits)
}

/// Counts the changes to the values (the window's panel shows the values anew when it moves:
/// a change made elsewhere, such as F11's window mode or the control channel's `pcset`).
pub static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn set(hash: u32, bits: u32) -> bool {
    let done = set_inner(hash, bits);
    if done {
        GENERATION.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    done
}

fn set_inner(hash: u32, bits: u32) -> bool {
    let mut g = STORE.lock();
    let Some(s) = g.as_mut() else { return false };
    let Some(d) = s.defs.get(&hash).cloned() else { return false };
    if let Some(Live::AudioDevice) = d.live {
        let path = s.path.as_ref().map(|p| p.with_file_name("audio-device.txt"));
        drop(g);
        let id = if bits == 0 { None } else { crate::audio::output_devices().get(bits as usize - 1).map(|d| d.0.clone()) };
        if let Some(p) = path {
            let text = id.clone().unwrap_or_default();
            if let Err(e) = std::fs::write(&p, format!("{text}\n")) {
                crate::warn!("pc settings: write {}: {e}", p.display());
            }
        }
        crate::audio::set_output_device(id);
        return true;
    }
    // Anti-Aliasing: the menu's index becomes the code kept (the normal path below stores it).
    let bits = if let Some(Live::AntiAliasing) = d.live { super::aa_list().get(bits as usize).map_or(super::AA_TAA, |(c, _)| *c) } else { bits };
    if let Some(Live::Display(k)) = d.live {
        drop(g);
        match k {
            0 => crate::display::set_monitor_index(bits),
            _ => crate::display::set_refresh_index(bits),
        }
        return true;
    }
    if s.values.get(&hash) == Some(&bits) {
        return true;
    }
    s.values.insert(hash, bits);
    crate::info!("pc settings: {} = {}", d.name, fmt(d.kind, bits));
    if let Some(p) = &s.path {
        let mut names: Vec<(&String, Kind, u32)> = s.values.iter().filter_map(|(h, v)| s.defs.get(h).map(|d| (&d.name, d.kind, *v))).collect();
        names.sort();
        let text: String = std::iter::once("# PriSm5 settings (the window's Settings and the setup app); written by the port\n".to_string())
            .chain(names.iter().map(|(n, k, v)| format!("{n} = {}\n", fmt(*k, *v))))
            .collect();
        if let Err(e) = std::fs::write(p, text) {
            crate::warn!("pc settings: write {}: {e}", p.display());
        }
    }
    true
}

/// A PC setting by name (`pcset`; the value as in pcsettings.txt).
pub fn set_by_name(name: &str, value: &str) -> Result<(), String> {
    let h = super::setting_hash(name);
    let kind = STORE.lock().as_ref().and_then(|s| s.defs.get(&h).map(|d| d.kind)).ok_or_else(|| format!("no PC setting {name}"))?;
    let bits = parse(kind, value).ok_or_else(|| format!("bad value '{value}' for {name}"))?;
    set(h, bits);
    super::apply();
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    /// An older version's render size, upscaler, upscaling mode, frame generation, aspect ratio
    /// and menu size are not read; the rest is. None of them is in the panel.
    #[test]
    fn settings_set_aside_are_not_read() {
        let gone = ["RenderScale", "AntiAliasing", "UpscaleMode", "FrameGeneration", "AspectRatio", "UiSize"];
        let names: Vec<String> = gone.iter().chain(&["Bloom", "FrameRateLimit"]).map(|n| format!("Setting_PC_{n}")).collect();
        let by_name: HashMap<String, (u32, Kind)> = names.iter().map(|n| (n.clone(), (super::super::setting_hash(n), Kind::Int))).collect();
        let text = "# old\nSetting_PC_RenderScale = 4\nSetting_PC_AntiAliasing = 3\nSetting_PC_UpscaleMode = 3\nSetting_PC_FrameGeneration = 1\nSetting_PC_AspectRatio = 2\nSetting_PC_UiSize = 2\nSetting_PC_Bloom = 0\nSetting_PC_FrameRateLimit = 2\n";
        let v = read_values(text, &by_name, std::path::Path::new("pcsettings.txt"));
        let h = |n: &str| super::super::setting_hash(n);
        assert_eq!(v.len(), 2);
        assert_eq!((v.get(&h("Setting_PC_Bloom")), v.get(&h("Setting_PC_FrameRateLimit"))), (Some(&0), Some(&2)));
        for n in gone {
            assert!(!v.contains_key(&h(&format!("Setting_PC_{n}"))), "{n} was read");
            assert!(!super::super::PANEL_IDS.contains(&n), "{n} is offered but not read");
        }
    }
}
