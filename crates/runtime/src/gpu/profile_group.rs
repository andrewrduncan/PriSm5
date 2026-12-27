//! Opt-in diagnostic selection of one ordered sequence of compute programs by code hash.
//! Use with DS_PROFILE_GPU=1 DS_PROFILE_GPU_STAMPS=big. Per-command timestamps serialize
//! selected work; only relative shares, not ordinary frame speed, may be inferred from them.
use std::sync::{OnceLock, atomic::{AtomicU64, Ordering::Relaxed}};

static PROGRAMS: OnceLock<Option<Vec<u64>>> = OnceLock::new();
static COMPLETE: AtomicU64 = AtomicU64::new(0);

fn parse(text: &str) -> Result<Vec<u64>, &'static str> {
    let words: Vec<_> = text.split(',').collect();
    if words.is_empty() || words.len() > 64 { return Err("expected 1..64 code hashes"); }
    words.into_iter().map(|word| {
        let word = word.trim().trim_start_matches("0x");
        u64::from_str_radix(word, 16).ok().filter(|&v| v != 0).ok_or("expected nonzero hexadecimal code hash")
    }).collect()
}

fn programs() -> Option<&'static [u64]> {
    PROGRAMS.get_or_init(|| std::env::var("DS_PROFILE_GPU_SEQUENCE").ok().map(|text| {
        parse(&text).unwrap_or_else(|why| {
            crate::warn!("DS_PROFILE_GPU_SEQUENCE: {why}; no commands selected");
            Vec::new()
        })
    })).as_deref()
}

pub fn enabled() -> bool { programs().is_some() }

#[derive(Default)]
pub struct Stepper { next: usize }

impl Stepper {
    fn step(&mut self, sequence: &[u64], code: u64) -> (bool, bool) {
        if sequence.is_empty() { self.next = 0; return (false, false); }
        if sequence.get(self.next) == Some(&code) {
            self.next += 1;
        } else if sequence[0] == code {
            self.next = 1;
        } else {
            self.next = 0;
            return (false, false);
        }
        let complete = self.next == sequence.len();
        if complete { self.next = 0; }
        (true, complete)
    }

    /// None leaves the ordinary stamping policy unchanged. Each executor tracks its own sequence.
    /// A mismatched prefix may have stamps already recorded; completed group counts and the
    /// frame capture must be checked before treating them as complete groups.
    pub fn advance(&mut self, code: u64) -> Option<bool> {
        programs().map(|sequence| {
            let (selected, complete) = self.step(sequence, code);
            if complete { COMPLETE.fetch_add(1, Relaxed); }
            selected
        })
    }
}

pub fn reset() { COMPLETE.store(0, Relaxed); }
pub fn report() -> String {
    if enabled() { format!("    selected compute sequence: {} complete groups (prefix stamps may precede a mismatch)\n", COMPLETE.load(Relaxed)) } else { String::new() }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn only_an_ordered_group_and_its_prefix_are_selected() {
        let mut s = Stepper::default();
        let group = [11, 22, 33];
        assert_eq!(s.step(&group, 22), (false, false));
        assert_eq!(s.step(&group, 11), (true, false));
        assert_eq!(s.step(&group, 99), (false, false));
        assert_eq!(s.step(&group, 33), (false, false));
        for _ in 0..2 {
            assert_eq!(s.step(&group, 11), (true, false));
            assert_eq!(s.step(&group, 22), (true, false));
            assert_eq!(s.step(&group, 33), (true, true));
        }
        assert_eq!(s.step(&group, 22), (false, false));
    }
    #[test]
    fn malformed_selection_never_means_all_programs() {
        assert_eq!(parse("0xb, 16,21"), Ok(vec![11,22,33]));
        for text in ["", "0", "zz", "1,", "1,,2"] { assert!(parse(text).is_err()); }
        assert!(parse(&vec!["1"; 65].join(",")).is_err());
        assert_eq!(Stepper::default().step(&[], 11), (false, false));
    }
}
