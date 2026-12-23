//! A title pack's `env.defaults` read with a mark per setting for which systems take it:
//! `KEY=VALUE  # on: both` (or `mac`, `linux`), the mark in the line's comment. An unmarked
//! setting is the Mac's alone, as every setting was before the marks: so a pack changes nothing on
//! Linux until a setting in it is marked, and the Mac's own reader (`recomp::patches::env_defaults`,
//! which drops comments) reads the same lines as before.
//!
//! Settings only choose switches the program already has; nothing here is per-title code.

/// Which systems a setting is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum On {
    Mac,
    Linux,
    Both,
}

/// One setting of a pack.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Setting {
    pub key: String,
    pub value: String,
    pub on: On,
}

/// The settings of one `env.defaults` text, or what is wrong with a line (an unknown mark).
pub fn parse(text: &str) -> Result<Vec<Setting>, String> {
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let (code, comment) = match line.split_once('#') {
            Some((c, m)) => (c.trim(), m),
            None => (line.trim(), ""),
        };
        let Some((key, value)) = code.split_once('=') else { continue };
        let key = key.trim();
        if key.is_empty() {
            continue;
        }
        let on = match comment.split_once("on:") {
            None => On::Mac,
            Some((_, mark)) => match mark.split_whitespace().next().unwrap_or("") {
                "mac" => On::Mac,
                "linux" => On::Linux,
                "both" => On::Both,
                other => return Err(format!("line {}: unknown mark 'on: {other}' (mac, linux or both)", n + 1)),
            },
        };
        out.push(Setting { key: key.to_string(), value: value.trim().to_string(), on });
    }
    Ok(out)
}

/// The settings of the title's pack for Linux (marked `linux` or `both`).
pub fn for_linux(id: &str) -> Result<Vec<Setting>, String> {
    let mut out = Vec::new();
    for f in title_packs::named("env.defaults").filter(|f| f.pack == id) {
        let all = parse(f.text).map_err(|e| format!("{}/{}: {e}", f.pack, f.name))?;
        out.extend(all.into_iter().filter(|s| s.on != On::Mac));
    }
    Ok(out)
}

/// Sets the title pack's Linux settings the environment doesn't already give (a value given by
/// hand wins), with a log line for each.
pub fn apply_linux(id: &str) {
    match for_linux(id) {
        Err(e) => crate::warn!("title pack: {e}; none of its settings applied"),
        Ok(settings) => apply(id, &settings),
    }
}

fn apply(id: &str, settings: &[Setting]) {
    for s in settings {
        match std::env::var(&s.key) {
            Ok(given) => crate::info!("{id}: {}={given} given, the title pack's {} not used", s.key, s.value),
            Err(_) => {
                crate::info!("{id}: {}={} (title pack)", s.key, s.value);
                unsafe { std::env::set_var(&s.key, &s.value) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unmarked_setting_is_the_macs_alone() {
        let s = parse("# a comment\nDS_A=1\nDS_B=2 # why\n").unwrap();
        assert!(s.iter().all(|s| s.on == On::Mac));
        assert_eq!(s.len(), 2);
    }

    #[test]
    fn marks_choose_the_systems() {
        let s = parse("DS_A=1 # on: both\nDS_B=2  # needed there too, on: linux\nDS_C=3 # on: mac\n").unwrap();
        assert_eq!(s.iter().map(|s| s.on).collect::<Vec<_>>(), vec![On::Both, On::Linux, On::Mac]);
        assert_eq!((s[0].key.as_str(), s[0].value.as_str()), ("DS_A", "1"));
    }

    #[test]
    fn an_unknown_mark_is_refused() {
        assert!(parse("DS_A=1 # on: windows\n").unwrap_err().contains("line 1"));
    }

    /// Every pack reads, and none has a setting for Linux alone: the Mac's reader doesn't know the
    /// marks yet, so it would take such a line as well.
    #[test]
    fn packs_read_and_mark_nothing_for_linux_alone() {
        for f in title_packs::named("env.defaults") {
            let s = parse(f.text).unwrap_or_else(|e| panic!("{}/{}: {e}", f.pack, f.name));
            assert!(s.iter().all(|s| s.on != On::Linux), "{}: 'on: linux' needs the Mac's reader to know the marks", f.pack);
        }
    }

    #[test]
    fn a_value_given_by_hand_wins() {
        let (given, unset) = ("DS_PACK_ENV_TEST_GIVEN", "DS_PACK_ENV_TEST_UNSET");
        unsafe {
            std::env::set_var(given, "hand");
            std::env::remove_var(unset);
        }
        let set = |key: &str| Setting { key: key.into(), value: "pack".into(), on: On::Both };
        apply("TEST00000", &[set(given), set(unset)]);
        assert_eq!(std::env::var(given).unwrap(), "hand");
        assert_eq!(std::env::var(unset).unwrap(), "pack");
    }
}
