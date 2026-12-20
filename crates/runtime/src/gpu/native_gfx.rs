//! Native graphics census (`DS_NATIVE_GFX=census`): which draws' register state the host-PM4
//! re-emitter would take natively. On every 30th flip, each draw's nonzero context, SH and
//! UCONFIG registers go through `backend_amd::pm4::reemit::State::from_guest` and
//! `Report::admit`. The verdict is cached per distinct state. Every 300 flips one line gives the
//! sampled draws admitted and the refusal reasons by count. Nothing is submitted; the
//! translated path is unchanged.

use super::cp::{Cp, Space};
use backend_amd::pm4::reemit::State;
use parking_lot::Mutex;
use std::collections::HashMap;

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_NATIVE_GFX").ok().as_deref() == Some("census"))
}

#[derive(Default)]
struct Census {
    /// State hash -> verdict (None: admitted).
    verdicts: HashMap<u64, Option<String>>,
    draws: u64,
    admitted: u64,
    refused: HashMap<String, u64>,
    last_flip: u64,
}

static CENSUS: Mutex<Option<Census>> = Mutex::new(None);

/// One draw (called with the CP state at the draw packet).
pub fn draw(cp: &Cp) {
    let flip = super::capture::flips();
    let mut g = CENSUS.lock();
    let c = g.get_or_insert_with(Census::default);
    if flip != c.last_flip {
        c.last_flip = flip;
        if flip % 300 == 0 && c.draws > 0 {
            let mut reasons: Vec<_> = c.refused.iter().collect();
            reasons.sort_by(|a, b| b.1.cmp(a.1));
            let top: Vec<String> = reasons.iter().take(6).map(|(r, n)| format!("{n}x {r}")).collect();
            crate::info!(
                "native gfx census (flip {flip}): {} of {} sampled draws admitted, {} distinct states; refused: {}",
                c.admitted,
                c.draws,
                c.verdicts.len(),
                if top.is_empty() { "none".into() } else { top.join("; ") }
            );
        }
    }
    if flip % 30 != 0 {
        return;
    }
    let mut words: Vec<(u32, u32)> = Vec::with_capacity(512);
    for (space, base, n) in [(Space::Ctx, 0x28000u32, 0x2000u32), (Space::Sh, 0xB000, 0x400), (Space::Uc, 0x30000, 0x4000)] {
        for i in 0..n {
            let v = cp.reg(space, i);
            if v != 0 {
                words.push((base + 4 * i, v));
            }
        }
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(&words, &mut h);
    let key = std::hash::Hasher::finish(&h);
    let verdict = c
        .verdicts
        .entry(key)
        .or_insert_with(|| {
            let (s, r) = State::from_guest(words);
            r.admit(&s).err()
        })
        .clone();
    c.draws += 1;
    match verdict {
        None => c.admitted += 1,
        Some(why) => *c.refused.entry(why).or_default() += 1,
    }
}
