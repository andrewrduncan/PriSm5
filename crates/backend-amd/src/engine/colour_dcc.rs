//! Colour targets the guest clears through their DCC metadata (a fast clear). Native colour
//! backings hold no DCC: draws write them uncompressed, and the guest's metadata describes
//! nothing there. So a guest write over a target's whole metadata (a compute or CP fill of clear
//! codes, as a title does before its G-buffer pass each frame) never reaches the backing, which
//! keeps the last frame's texels; a pass that accumulates into it grows until it is NaN.
//!
//! Such a write leaves a check on the target. The next draw onto it first runs two passes on the
//! GPU (the metadata is written in the same submission, so the CPU cannot see it yet): the first
//! reads every metadata dword and raises a flag if any is not the clear-to-0000 code (0x00); the
//! second zeroes the backing the draw binds unless the flag is up. Any other code (0xff:
//! uncompressed, keep the texels; 0x40/0x80/0xc0/0x20: clears to 0001/1110/1111/the register
//! colour, which need the target's format; or real compressed blocks) leaves the backing alone,
//! and the CPU counts it in the skip table at the target's next check ('colour metadata mixed').
//! A target bound for the first time (or with new metadata) is checked too: metadata that is all
//! 0x00 means cleared, whoever wrote it. A check is consumed only when the node of its draw is
//! accepted (with the depth effects, NATIVE 702c1012); a refused draw's fill never ran. A
//! metadata range not live in the VM is not checked; a checked one is among the draw's reads.
//! `DS_NATIVE_DIAG_OFF=dcc-clear` turns the check off.
use super::*;
use crate::pm4::gfx12_state;
use crate::pm4::{Dispatch, Ib};

/// A colour target's guest metadata, and whether a guest write over it is still to be checked.
pub(super) struct Dcc {
    meta: u64,
    meta_bytes: u64,
    check: bool,
    /// Its dword in the flag buffer, and whether a check of it was submitted (whose flag the
    /// next check reads before it is reset).
    flag: Option<u32>,
    checked: bool,
}

/// Dwords of the flag buffer: targets with metadata that a check can name.
const FLAGS: u32 = 1024;

/// Bytes of a colour surface's DCC metadata that its texels need: a byte for each 256 bytes of
/// data, in whole dwords. (The guest's allocation may be larger, for alignment.)
fn meta_bytes(data: u64) -> u64 {
    data.div_ceil(256).next_multiple_of(4)
}

/// Whether a write of `[start, end)`, with `value` throughout when known (a CP fill), may have
/// cleared the metadata of `meta_bytes` at `meta`: it covers all of it and little else (a view
/// of a whole pool says nothing about this surface), and a known value is the 0000 code.
fn meta_cleared(meta: u64, meta_bytes: u64, start: u64, end: u64, value: Option<u32>) -> bool {
    meta_bytes != 0 && start <= meta && meta.saturating_add(meta_bytes) <= end
        && end - start <= meta_bytes.saturating_mul(4).max(1 << 20)
        && value.is_none_or(|v| v == 0)
}

/// Both passes: s0:1 the backing, s2:3 the metadata, s4:5 the flag, s6 the offset of the
/// metadata's last dword, s7 the group.
const RSRC2: u32 = (7 << 1) | (1 << 7);
/// 64 lanes of a dword each over the metadata (past its end: the last dword again); any dword
/// not 0x00000000 raises the flag.
const CHECK: &str = "\
s_lshl_b32 s8, s7, 8
v_lshlrev_b32 v0, 2, v0
v_add_nc_u32 v0, s8, v0
v_min_u32 v0, s6, v0
global_load_dword v1, v0, s[2:3]
s_waitcnt vmcnt(0)
v_cmp_ne_u32_e32 vcc, 0, v1
s_cbranch_vccz L1
v_mov_b32_e32 v2, 0
v_mov_b32_e32 v3, 1
global_store_dword v2, v3, s[4:5]
L1:
s_endpgm
";
/// 64 lanes of 16 bytes of the backing, zeroed unless the flag is up.
const FILL: &str = "\
s_load_dword s8, s[4:5], 0x0
s_waitcnt lgkmcnt(0)
s_cmp_lg_u32 s8, 0
s_cbranch_scc1 L1
s_lshl_b32 s9, s7, 10
v_lshlrev_b32 v0, 4, v0
v_add_nc_u32 v0, s9, v0
v_mov_b32_e32 v4, 0
v_mov_b32_e32 v5, 0
v_mov_b32_e32 v6, 0
v_mov_b32_e32 v7, 0
global_store_dwordx4 v0, v[4:7], s[0:1]
L1:
s_endpgm
";

/// The user data of the check of `meta_bytes` at `meta` and the fill of `bytes` at `va`, with
/// the flag at `flag`, and the groups of each (None: not whole 1 KiB fill groups or dwords).
fn launch(va: u64, bytes: u64, meta: u64, meta_bytes: u64, flag: u64) -> Option<([u32; 7], u32, u32)> {
    (bytes != 0 && bytes % 1024 == 0 && meta % 4 == 0 && meta_bytes >= 4 && meta_bytes % 4 == 0).then(|| {
        ([va as u32, (va >> 32) as u32, meta as u32, (meta >> 32) as u32, flag as u32, (flag >> 32) as u32, (meta_bytes - 4) as u32],
            u32::try_from(meta_bytes.div_ceil(256)).unwrap_or(u32::MAX), u32::try_from(bytes / 1024).unwrap_or(u32::MAX))
    })
}

/// What the checks found, as the skip table names it: (mixed, cleared) of `flags` read back.
fn tally(flags: &[u32]) -> (u64, u64) {
    let mixed = flags.iter().filter(|&&f| f != 0).count() as u64;
    (mixed, flags.len() as u64 - mixed)
}

impl NativeBackend {
    /// A draw binds the colour target at guest `base`, of `data` bytes, with these registers.
    pub(super) fn gfx12_colour_dcc_bound(&self, base: u64, info: u32, dcc_base: u64, data: u64) {
        let mut targets = self.graphics.colour_dcc.lock().unwrap();
        if info & (1 << 28) == 0 || dcc_base == 0 {
            targets.remove(&base);
            return;
        }
        let meta_bytes = meta_bytes(data);
        // (First bound, or with new metadata: checked at this draw.)
        let flag = (!targets.contains_key(&base)).then(|| free_slot(&targets)).flatten();
        let entry = targets.entry(base).or_insert(Dcc { meta: dcc_base, meta_bytes, check: true,
            flag, checked: false });
        if (entry.meta, entry.meta_bytes) != (dcc_base, meta_bytes) {
            (entry.meta, entry.meta_bytes, entry.check) = (dcc_base, meta_bytes, true);
        }
    }

    /// Guest work other than a draw writes `[va, va + bytes)`, with `value` throughout if known.
    pub(super) fn gfx12_colour_meta_written(&self, va: u64, bytes: u64, value: Option<u32>) {
        if crate::watchdog::diag_off("dcc-clear") {
            return;
        }
        for (base, dcc) in self.graphics.colour_dcc.lock().unwrap().iter_mut() {
            if meta_cleared(dcc.meta, dcc.meta_bytes, va, va.saturating_add(bytes), value) {
                if !dcc.check {
                    gfx12_state::warn_bringup(format!("colour {base:#x}: its metadata at {:#x} written ({va:#x}+{bytes:#x}, value {value:x?}), checked for a clear at its next draw", dcc.meta));
                }
                dcc.check = true;
            }
        }
    }

    /// The packets that clear the bound targets `(guest base, backing va, bytes)` whose metadata
    /// was written as a clear, those targets' bases (`gfx12_colour_dcc_drawn` once the draw is
    /// built) and the metadata ranges the packets read.
    pub(super) fn gfx12_colour_dcc_fills(&self, bound: &[(u64, u64, u64)]) -> Result<(Vec<u32>, Vec<u64>, Vec<(u64, u64)>), String> {
        let wanted = {
            let targets = self.graphics.colour_dcc.lock().unwrap();
            bound.iter().any(|(base, ..)| targets.get(base).is_some_and(|dcc| dcc.check && dcc.flag.is_some()))
        };
        if !wanted || crate::watchdog::diag_off("dcc-clear") {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let lift = |listing: &str| -> Result<(u64, u32), String> {
            let program = self.bridge.lift(self.gfx, listing, Some(RSRC2), 0)?;
            Ok((self.place(&program, Access::default())?.va, program.vgprs))
        };
        let (check, fill, flags) = self.graphics.colour_dcc_fill.get_or_init(|| {
            Ok((lift(CHECK)?, lift(FILL)?, GpuBuf::shader_data(&self.dev, u64::from(FLAGS) * 4, false)?))
        }).as_ref().map_err(Clone::clone)?;
        let mut due = Vec::new();
        let mut read_back = Vec::new();
        {
            let mut targets = self.graphics.colour_dcc.lock().unwrap();
            for &(base, va, bytes) in bound {
                let Some(dcc) = targets.get_mut(&base).filter(|dcc| dcc.check) else { continue };
                let Some(slot) = dcc.flag else { continue };
                if !self.queues.vm().gpu_live(dcc.meta, dcc.meta_bytes) {
                    gfx12_state::warn_bringup(format!("colour {base:#x}: metadata {:#x}+{:#x} not live in the VM, not checked", dcc.meta, dcc.meta_bytes));
                    continue;
                }
                let at = u64::from(slot) * 4;
                if dcc.checked {
                    // (The last check's flag: a frame or more ago, so as a rule retired.)
                    let mut word = [0u8; 4];
                    flags.read(at, &mut word);
                    let mixed = u32::from_le_bytes(word) != 0;
                    read_back.push(u32::from(mixed));
                    if mixed {
                        self.skipped.note_row(&format!("colour metadata mixed: compressed guest data, target {base:#x} metadata {:#x}", dcc.meta));
                    }
                }
                match launch(va, bytes, dcc.meta, dcc.meta_bytes, flags.va + at) {
                    Some(l) => due.push((base, at, l, (dcc.meta, dcc.meta_bytes))),
                    None => gfx12_state::warn_bringup(format!("colour {base:#x}: metadata written, but {bytes:#x} bytes are not whole fill groups")),
                }
            }
        }
        let (mixed, cleared) = tally(&read_back);
        for _ in 0..mixed {
            super::time("draw: colour metadata mixed, not cleared", Duration::ZERO);
        }
        for _ in 0..cleared {
            super::time("draw: colour metadata clear applied", Duration::ZERO);
        }
        if due.is_empty() {
            return Ok((Vec::new(), Vec::new(), Vec::new()));
        }
        let dispatch = |ib: &mut Ib, code: (u64, u32), user: &[u32; 7], groups: u32| ib.dispatch(&Dispatch {
            code_va: code.0, rsrc1: ((code.1.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
            rsrc2: RSRC2, rsrc3: 0, tmpring: 0, initiator: 1,
            threads: [64, 1, 1], groups: [groups, 1, 1],
            user: user.to_vec(),
        });
        let mut ib = Ib::for_ring(true, false);
        for (_, at, ..) in &due {
            ib.write_data(flags.va + at, &[0]);
        }
        // (The metadata's writer ran before, in this queue's order. The CP's flag writes and the
        // shaders' meet past GL2: written back and invalidated each time.)
        ib.acquire_inv();
        for (_, _, (user, check_groups, _), _) in &due {
            dispatch(&mut ib, *check, user, *check_groups);
        }
        ib.cs_partial_flush();
        ib.acquire_inv();
        for (_, _, (user, _, fill_groups), _) in &due {
            dispatch(&mut ib, *fill, user, *fill_groups);
        }
        ib.cs_partial_flush();
        ib.acquire_inv();
        super::time("draw: colour metadata clear checked", Duration::ZERO);
        let reads = due.iter().map(|&(.., range)| range).collect();
        Ok((ib.w, due.into_iter().map(|(base, ..)| base).collect(), reads))
    }

    /// The draw that checked these targets' metadata was built: consumed when its node is
    /// accepted (`commit_node_colour_dcc`).
    pub(super) fn gfx12_colour_dcc_drawn(&self, bases: &[u64]) {
        if !bases.is_empty() {
            NODE_DCC.with(|n| n.borrow_mut().extend_from_slice(bases));
        }
    }

    /// The current node was accepted: its checks are consumed, and their flags read next time.
    pub(super) fn commit_node_colour_dcc(&self) {
        let bases = NODE_DCC.with(|n| std::mem::take(&mut *n.borrow_mut()));
        if bases.is_empty() {
            return;
        }
        let mut targets = self.graphics.colour_dcc.lock().unwrap();
        consume(&mut targets, &bases);
    }
}

/// The lowest flag dword no target holds (CODEX 07:54: after a target is dropped, the map's size
/// may name a dword another target still holds).
fn free_slot(targets: &HashMap<u64, Dcc>) -> Option<u32> {
    let held: std::collections::HashSet<u32> = targets.values().filter_map(|dcc| dcc.flag).collect();
    (0..FLAGS).find(|slot| !held.contains(slot))
}

/// Checks run by an accepted node: done, and their flags hold a result.
fn consume(targets: &mut HashMap<u64, Dcc>, bases: &[u64]) {
    for base in bases {
        if let Some(dcc) = targets.get_mut(base) {
            (dcc.check, dcc.checked) = (false, true);
        }
    }
}

thread_local! {
    /// The current node's checked targets, consumed when it is accepted.
    static NODE_DCC: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The current node was refused (or a list starts): its checks stay due.
pub(super) fn refuse_node_colour_dcc() {
    NODE_DCC.with(|n| n.borrow_mut().clear());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_is_a_byte_for_each_256_bytes_of_data() {
        // 2560x1440 RGBA16F: the title's 120 KiB fill covers these 112.5 KiB.
        assert_eq!(meta_bytes(2560 * 1440 * 8), 115_200);
        assert_eq!(meta_bytes(1), 4);
    }

    #[test]
    fn a_write_over_the_whole_metadata_and_little_else_is_a_clear() {
        let (meta, bytes) = (0x3_ac42_2000, 115_200);
        // The compute fill: 7680 lanes of 16 bytes, value unknown.
        assert!(meta_cleared(meta, bytes, meta, meta + 7680 * 16, None));
        // A CP fill of the 0000 code; of 0xff (uncompressed: the texels stand) it is not.
        assert!(meta_cleared(meta, bytes, meta, meta + bytes, Some(0)));
        assert!(!meta_cleared(meta, bytes, meta, meta + bytes, Some(u32::MAX)));
        // Part of it, or a whole pool around it.
        assert!(!meta_cleared(meta, bytes, meta, meta + bytes - 4, None));
        assert!(!meta_cleared(meta, bytes, meta + 4, meta + bytes + 4, None));
        assert!(!meta_cleared(meta, bytes, 0, 1 << 32, None));
        assert!(!meta_cleared(meta, 0, meta, meta + 4, None));
    }

    /// Runs where a bridge was built (DS_NATIVE_ACO set): both passes assemble and lift for GFX12.
    #[test]
    fn the_passes_lift_when_a_bridge_is_present() {
        let Ok(path) = std::env::var("DS_NATIVE_ACO") else { return };
        let bridge = crate::program::aco::Bridge::load(&path).unwrap();
        for listing in [CHECK, FILL] {
            let lifted = bridge.lift_wave(GfxLevel::Gfx12, 64, listing, Some(RSRC2), 0).unwrap();
            assert!(!lifted.code.is_empty());
        }
    }

    #[test]
    fn the_check_covers_every_metadata_dword_and_the_fill_whole_groups() {
        let (user, check, fill) = launch(0x1_2345_0000, 2560 * 1440 * 8, 0x3_ac42_2000, 115_200, 0x5_0000_0010).unwrap();
        // 115,200 bytes: 28,800 dwords, 450 groups of 64 lanes.
        assert_eq!((check, fill), (450, 28_800));
        assert_eq!(user, [0x2345_0000, 1, 0xac42_2000, 3, 0x10, 5, 115_196]);
        // A last group in part: its lanes past the end read the last dword again.
        assert_eq!(launch(0, 1024, 0x1000, 260, 0).map(|l| l.1), Some(2));
        assert_eq!(launch(0, 1000, 0x1000, 4, 0), None);
        assert_eq!(launch(0, 1024, 0x1002, 4, 0), None);
    }

    /// What the check computes, on the CPU: every dword (the CHECK pass's lanes, clamped to the
    /// last), the flag up if any is not 0x00 codes.
    fn flag_of(meta: &[u32]) -> u32 {
        let last = meta.len() - 1;
        let groups = (meta.len() * 4).div_ceil(256);
        u32::from((0..groups * 64).any(|lane| meta[lane.min(last)] != 0))
    }

    /// CODEX 07:44: a check is consumed only by an accepted node; a refused draw's stays due.
    #[test]
    fn a_refused_draw_leaves_its_check_due() {
        let mut targets = HashMap::new();
        targets.insert(0x1000, Dcc { meta: 0x2000, meta_bytes: 64, check: true, flag: Some(0), checked: false });
        NODE_DCC.with(|n| n.borrow_mut().push(0x1000));
        refuse_node_colour_dcc();
        consume(&mut targets, &NODE_DCC.with(|n| std::mem::take(&mut *n.borrow_mut())));
        assert!(targets[&0x1000].check && !targets[&0x1000].checked);
        consume(&mut targets, &[0x1000]);
        assert!(!targets[&0x1000].check && targets[&0x1000].checked);
    }

    /// CODEX 07:54: a dropped target's dword is reused, never one another target holds.
    #[test]
    fn every_target_has_its_own_flag() {
        let dcc = |flag| Dcc { meta: 0, meta_bytes: 4, check: false, flag: Some(flag), checked: false };
        let mut targets = HashMap::new();
        targets.insert(1, dcc(0));
        targets.insert(2, dcc(1));
        targets.insert(3, dcc(2));
        targets.remove(&1);
        // (The map's size, 2, is target 3's dword.)
        assert_eq!(free_slot(&targets), Some(0));
        targets.insert(4, dcc(0));
        assert_eq!(free_slot(&targets), Some(3));
        let full: HashMap<u64, Dcc> = (0..FLAGS).map(|i| (u64::from(i), dcc(i))).collect();
        assert_eq!(free_slot(&full), None);
    }

    #[test]
    fn one_compressed_dword_anywhere_keeps_the_backing_and_is_counted() {
        let mut meta = vec![0u32; 28_800];
        assert_eq!(flag_of(&meta), 0);
        // One block of real compressed data in the middle quarter: no fill, counted once.
        meta[28_800 * 3 / 8] = 0x0000_ff00;
        assert_eq!(flag_of(&meta), 1);
        assert_eq!(tally(&[flag_of(&meta)]), (1, 0));
        // Only the last dword.
        let mut last = vec![0u32; 65];
        last[64] = 0xc0;
        assert_eq!(flag_of(&last), 1);
        assert_eq!(tally(&[0, 0, 1]), (1, 2));
    }
}
