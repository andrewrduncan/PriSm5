//! The CPU model of the GPU-side translator for command lists the guest GPU builds itself
//! (overhaul/GPU-SIDE-CP.md, "First real case"; R2 07:51Z). A guest compute pass writes a list of
//! dispatch records that the guest CP then branches into; its words do not exist when we submit,
//! so only a pass on the GPU can translate it, and that pass must match this model word for word.
//!
//! The model parses the list against a closed whitelist (one-dword NOPs; LOAD_SH_REG_INDEX in
//! its offset-and-data form; SET_SH_REG; DISPATCH_INDIRECT; one closing COND_INDIRECT_BUFFER that
//! returns to the known address), applies each record's register pairs and values to an allowed
//! set of compute SH registers, maps the guest program to placed host code through a table, and
//! gives the host dispatches. Anything else refuses at its dword: the caller then takes today's
//! CPU path for the list, never skips it.

/// SH register offsets (dwords from 0x2c00) a record may set.
const NUM_THREAD: std::ops::RangeInclusive<u32> = 0x207..=0x209;
const PGM_LO: u32 = 0x20c;
const PGM_HI: u32 = 0x20d;
const RSRC1: u32 = 0x212;
const RSRC2: u32 = 0x213;
const RESOURCE_LIMITS: u32 = 0x215;
const RSRC3: u32 = 0x228;
const USER_DATA: std::ops::RangeInclusive<u32> = 0x240..=0x24f;

/// DISPATCH_INITIATOR bits a record may set: COMPUTE_SHADER_EN, PARTIAL_TG_EN,
/// FORCE_START_AT_000, USE_THREAD_DIMENSIONS, ORDER_MODE, CS_W32_EN.
const INITIATOR_ALLOWED: u32 = 1 | 1 << 1 | 1 << 2 | 1 << 5 | 1 << 6 | 1 << 15;

/// Why the list goes to the CPU path, at a dword of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refusal {
    Opcode { at: usize, op: u32 },
    Truncated { at: usize },
    /// A packet's fields outside the forms admitted (shader type, index mode, data format).
    Form { at: usize },
    Register { at: usize, reg: u32 },
    Source { at: usize, va: u64 },
    Initiator { at: usize, bits: u32 },
    Program { at: usize, va: u64 },
    /// A dispatch before a program and all of its registers were set.
    Unset { at: usize },
    Tail { at: usize },
    NoTail,
    /// The host records do not fit the host list's fixed size.
    Capacity,
}

impl Refusal {
    /// The status words the GPU pass writes for it: (code, dword); the ok status is (0, 0).
    pub fn code(&self) -> (u32, u32) {
        let (code, at) = match *self {
            Refusal::Opcode { at, .. } => (1, at),
            Refusal::Truncated { at } => (2, at),
            Refusal::Form { at } => (3, at),
            Refusal::Register { at, .. } => (4, at),
            Refusal::Source { at, .. } => (5, at),
            Refusal::Initiator { at, .. } => (6, at),
            Refusal::Program { at, .. } => (7, at),
            Refusal::Unset { at } => (8, at),
            Refusal::Tail { at } => (9, at),
            Refusal::NoTail => (10, 0),
            Refusal::Capacity => (11, 0),
        };
        (code, at as u32)
    }
}

/// One dispatch of the list as the guest wrote it, with its state at the dispatch.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuestDispatch {
    pub at: usize,
    pub program: u64,
    pub rsrc: [u32; 3],
    pub threads: [u32; 3],
    pub user: [u32; 16],
    pub args_offset: u32,
    pub initiator: u32,
}

/// A placed host program for a guest one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostProgram {
    pub va: u64,
    pub rsrc1: u32,
    pub rsrc2: u32,
}

/// The translator's inputs besides the list: where the list returns to, the user data the caller
/// had set before its branch (the CPU's register file: known values, by register), which guest
/// ranges are live and not shadowed (LOAD sources), the register pairs at a source (the GPU reads
/// them), and the program table, keyed (guest code VA, RSRC1, RSRC2, wave32).
pub struct Inputs<'a> {
    pub return_va: u64,
    pub user_in: [Option<u32>; 16],
    pub readable: &'a dyn Fn(u64, u64) -> bool,
    pub pairs: &'a dyn Fn(u64, u32) -> Option<Vec<(u32, u32)>>,
    pub programs: &'a dyn Fn(u64, u32, u32, bool) -> Option<HostProgram>,
}

#[derive(Default, Clone)]
struct Sh {
    pgm: [Option<u32>; 2],
    rsrc: [Option<u32>; 3],
    threads: [Option<u32>; 3],
    user: [Option<u32>; 16],
}

impl Sh {
    fn set(&mut self, reg: u32, value: u32) -> bool {
        match reg {
            PGM_LO => self.pgm[0] = Some(value),
            PGM_HI => self.pgm[1] = Some(value),
            RSRC1 => self.rsrc[0] = Some(value),
            RSRC2 => self.rsrc[1] = Some(value),
            RSRC3 => self.rsrc[2] = Some(value),
            RESOURCE_LIMITS => {}
            r if NUM_THREAD.contains(&r) => self.threads[(r - 0x207) as usize] = Some(value),
            r if USER_DATA.contains(&r) => self.user[(r - 0x240) as usize] = Some(value),
            _ => return false,
        }
        true
    }
}

/// A packet's 48-bit address as the VM takes it: bit 47 extended through the top.
fn canonical(va: u64) -> u64 {
    ((va << 16) as i64 >> 16) as u64
}

/// The guest dispatches of `words` (state carried in from before the list: `sh_in`, none known
/// here), or why not.
fn parse(words: &[u32], inputs: &Inputs<'_>) -> Result<Vec<GuestDispatch>, Refusal> {
    // (CODEX 08:01: the caller's user data, or a refusal for a dispatch that reads one unknown.)
    let mut sh = Sh { user: inputs.user_in, ..Sh::default() };
    let mut out = Vec::new();
    let mut at = 0;
    while at < words.len() {
        let header = words[at];
        // One-dword NOP (type 3, count 0x3fff, opcode 0x10: the filler).
        if header == 0xffff_1000 {
            at += 1;
            continue;
        }
        if header >> 30 != 3 {
            return Err(Refusal::Opcode { at, op: header });
        }
        let op = header >> 8 & 0xff;
        let len = ((header >> 16 & 0x3fff) + 1) as usize;
        let body = words.get(at + 1..at + 1 + len).ok_or(Refusal::Truncated { at })?;
        match (op, len) {
            // LOAD_SH_REG_INDEX, offset-and-data: address (INDEX 0), high, pairs (DATA_FORMAT 1).
            (0x63, 3) => {
                if header & 0xff != 0 || body[0] & 3 != 0 {
                    return Err(Refusal::Form { at });
                }
                let va = canonical(u64::from(body[0]) | u64::from(body[1] & 0xffff) << 32);
                let count = body[2] & 0x3fff;
                if count == 0 || !(inputs.readable)(va, u64::from(count) * 8) {
                    return Err(Refusal::Source { at, va });
                }
                let pairs = (inputs.pairs)(va, count).ok_or(Refusal::Source { at, va })?;
                for (reg, value) in pairs {
                    if !sh.set(reg & 0xffff, value) {
                        return Err(Refusal::Register { at, reg });
                    }
                }
            }
            // SET_SH_REG (compute): offset, values.
            (0x76, n) if n >= 2 => {
                if header & 0xfd != 0 {
                    return Err(Refusal::Form { at });
                }
                for (i, &value) in body[1..].iter().enumerate() {
                    let reg = (body[0] & 0xffff) + i as u32;
                    if !sh.set(reg, value) {
                        return Err(Refusal::Register { at, reg });
                    }
                }
            }
            // DISPATCH_INDIRECT (gfx ring, compute): offset from SET_BASE, initiator.
            (0x16, 2) => {
                let initiator = body[1];
                if initiator & !INITIATOR_ALLOWED != 0 || initiator & 1 == 0 {
                    return Err(Refusal::Initiator { at, bits: initiator });
                }
                let (Some(lo), Some(hi), Some(r1), Some(r2)) = (sh.pgm[0], sh.pgm[1], sh.rsrc[0], sh.rsrc[1]) else {
                    return Err(Refusal::Unset { at });
                };
                let [Some(x), Some(y), Some(z)] = sh.threads else { return Err(Refusal::Unset { at }) };
                // The program reads RSRC2.USER_SGPR of them: each must be known.
                let reads = (r2 >> 1 & 31).min(16) as usize;
                if sh.user[..reads].iter().any(Option::is_none) {
                    return Err(Refusal::Unset { at });
                }
                out.push(GuestDispatch {
                    at, program: u64::from(lo) << 8 | u64::from(hi & 0xff) << 40,
                    rsrc: [r1, r2, sh.rsrc[2].unwrap_or(0)], threads: [x, y, z], user: sh.user.map(|u| u.unwrap_or(0)),
                    args_offset: body[0], initiator,
                });
            }
            // COND_INDIRECT_BUFFER: only as the last packet, always taken, back to the caller.
            (0x3f, 13) => {
                let target = canonical(u64::from(body[7]) | u64::from(body[8] & 0xffff) << 32);
                let always = body[0] == 1 && body[3..7].iter().all(|&w| w == 0);
                let rest_nop = words[at + 1 + len..].iter().all(|&w| w == 0xffff_1000);
                if !always || target != inputs.return_va || !rest_nop {
                    return Err(Refusal::Tail { at });
                }
                return Ok(out);
            }
            _ => return Err(Refusal::Opcode { at, op }),
        }
        at += 1 + len;
    }
    Err(Refusal::NoTail)
}

/// The host dispatches for `words`: each guest dispatch with its program placed.
pub fn translate(words: &[u32], inputs: &Inputs<'_>) -> Result<Vec<(GuestDispatch, HostProgram)>, Refusal> {
    parse(words, inputs)?.into_iter().map(|d| {
        let wave32 = d.initiator & 1 << 15 != 0;
        let host = (inputs.programs)(d.program, d.rsrc[0], d.rsrc[1], wave32).ok_or(Refusal::Program { at: d.at, va: d.program })?;
        Ok((d, host))
    }).collect()
}

/// Dwords of one host record (`host_list`): every record the same length, so that a GPU pass
/// can write record `n` at `n * HOST_RECORD` while it parses.
pub const HOST_RECORD: usize = 66;

/// The host (gfx12 graphics ring) list for translated dispatches: per dispatch the full compute
/// state and an indirect dispatch at `args_base` (the guest's dispatch-indirect base) plus its
/// offset, as `pm4::Ib::dispatch_indirect` emits it; all sixteen user-data registers, so that
/// records are equal in length. The GPU pass writes exactly these words.
pub fn host_list(dispatches: &[(GuestDispatch, HostProgram)], args_base: u64) -> Vec<u32> {
    let mut ib = crate::pm4::Ib::new(true);
    for (d, host) in dispatches {
        let start = ib.w.len();
        let dispatch = crate::pm4::Dispatch {
            code_va: host.va, rsrc1: host.rsrc1, rsrc2: host.rsrc2, rsrc3: 0, threads: d.threads,
            groups: [0; 3], tmpring: 0, user: d.user.to_vec(), initiator: d.initiator,
        };
        ib.dispatch_indirect(&dispatch, args_base.wrapping_add(u64::from(d.args_offset)), false);
        debug_assert_eq!(ib.w.len() - start, HOST_RECORD);
    }
    ib.w
}

/// The host list padded to `capacity` dwords (the IB size fixed at submit) with one NOP over the
/// rest; None when the records do not fit (the list then refuses).
pub fn host_list_padded(dispatches: &[(GuestDispatch, HostProgram)], args_base: u64, capacity: usize) -> Option<Vec<u32>> {
    let mut words = host_list(dispatches, args_base);
    let rest = capacity.checked_sub(words.len())?;
    match rest {
        0 => {}
        // (A NOP's body is at most 0x3fff + 1 dwords; one-dword NOPs for a single dword.)
        1 => words.push(0xffff_1000),
        n if n - 2 < 0x4000 => {
            words.push(3 << 30 | ((n as u32 - 2) << 16) | 0x10 << 8);
            words.resize(capacity, 0);
        }
        _ => return None,
    }
    Some(words)
}

/// The whole translation as the GPU pass does it, in its order: the list parses (its first
/// refusal), then every program is placed (the first not placed), then the records fit
/// `capacity`. The words: the records and the padding NOP's header (its body is not written).
pub fn translate_host(words: &[u32], inputs: &Inputs<'_>, args_base: u64, capacity: usize) -> Result<Vec<u32>, Refusal> {
    let dispatches = translate(words, inputs)?;
    let mut host = host_list_padded(&dispatches, args_base, capacity).ok_or(Refusal::Capacity)?;
    host.truncate((dispatches.len() * HOST_RECORD + 1).min(capacity));
    Ok(host)
}

/// The GPU pass's state lanes: 0-15 user data, 16/17 program, 18-20 RSRC1-3, 21-23 thread
/// counts, 24 RESOURCE_LIMITS (kept nowhere); for the host record also 25/26 the args address and
/// 27 the initiator as emitted.
const LANE_PGM: u32 = 16;
const LANE_RSRC: u32 = 18;
const LANE_THREADS: u32 = 21;
const LANE_SINK: u32 = 24;
const LANE_ARGS: u32 = 25;
const LANE_INITIATOR: u32 = 27;

/// Each SH register from 0x200 to 0x24f: its lane, or 0xff when a list may not set it.
pub fn reg_slots() -> [u32; 0x50] {
    std::array::from_fn(|i| match 0x200 + i as u32 {
        r if USER_DATA.contains(&r) => r - 0x240,
        PGM_LO => LANE_PGM,
        PGM_HI => LANE_PGM + 1,
        RSRC1 => LANE_RSRC,
        RSRC2 => LANE_RSRC + 1,
        RSRC3 => LANE_RSRC + 2,
        r if NUM_THREAD.contains(&r) => LANE_THREADS + (r - 0x207),
        RESOURCE_LIMITS => LANE_SINK,
        _ => 0xff,
    })
}

/// The host record as a template and, for each of its words, the lane it takes (`u32::MAX`:
/// the template's word): found by encoding a record whose every variable word is a marker.
pub fn host_template() -> (Vec<u32>, Vec<u32>) {
    let marker = |lane: u32| 0x5a5a_0004 | lane << 8;
    let short = |lane: u32| 0x5a_0004 | lane << 8;
    let d = GuestDispatch {
        at: 0, program: 0, rsrc: [0; 3], threads: [21, 22, 23].map(marker), user: std::array::from_fn(|i| marker(i as u32)),
        args_offset: 0, initiator: marker(LANE_INITIATOR),
    };
    let host = HostProgram { va: u64::from(short(LANE_PGM + 1)) << 40 | u64::from(marker(LANE_PGM)) << 8,
        rsrc1: marker(LANE_RSRC), rsrc2: marker(LANE_RSRC + 1) };
    let args = u64::from(marker(LANE_ARGS + 1)) << 32 | u64::from(marker(LANE_ARGS));
    let template = host_list(&[(d, host)], args);
    let map = template.iter().map(|&w| match w {
        w if w & 0xffff_00ff == 0x5a5a_0004 => w >> 8 & 0xff,
        w if w == short(LANE_PGM + 1) => LANE_PGM + 1,
        _ => u32::MAX,
    }).collect();
    (template, map)
}

/// The user SGPRs of the GPU pass (s0:1, its parameter block) and the block, in dwords:
/// 0-1 the list, 2-3 its return address, 4-5 the register slots, 6-7 the program table (twelve
/// its count, then `program_entry`s; an entry counts only once its valid word is 1), 8-9 the live ranges (start, end: four dwords), 10-11 the host list, 12-13 the record
/// template, 14-15 its lane map, 16-17 the status (`status`), 18-19 the args base,
/// 20 the list's dwords, 21 the known user data (a bit each), 22 unused (the table holds its count), 23 ranges, 24 the
/// host list's capacity in dwords, 25-40 the caller's user data.
pub const PASS_RSRC2: u32 = 2 << 1;
pub const PASS: &str = include_str!("gpu_list_pass.s");

/// Dwords of a program-table entry, and the one written last: an entry is the pass's only
/// when that word is 1 (R2 08:46 (3): a half-written entry refuses, never jumps into junk).
pub const ENTRY_DWORDS: usize = 12;
pub const ENTRY_VALID: usize = 9;

/// A program-table entry: guest PGM_LO, PGM_HI, RSRC1, RSRC2, wave32; host PGM_LO, PGM_HI,
/// RSRC1, RSRC2; valid; two spare.
pub fn program_entry(guest: u64, rsrc1: u32, rsrc2: u32, wave32: bool, host: HostProgram) -> [u32; ENTRY_DWORDS] {
    [(guest >> 8) as u32, (guest >> 40) as u32 & 0xff, rsrc1, rsrc2, u32::from(wave32),
        (host.va >> 8) as u32, (host.va >> 40) as u32, host.rsrc1, host.rsrc2, 1, 0, 0]
}

/// Appends entries to the table the pass reads, as the CPU places programs at retire: each
/// entry's words, a store fence, its valid word, a fence, then the count. A pass running
/// meanwhile sees an entry complete or not at all (`write` is any store into the table's
/// memory, by dword).
pub struct ProgramTable {
    pub count: u32,
    pub capacity: u32,
}

impl ProgramTable {
    pub fn append(&mut self, entry: [u32; ENTRY_DWORDS], write: &mut dyn FnMut(usize, u32)) -> bool {
        if self.count >= self.capacity {
            return false;
        }
        let at = 1 + self.count as usize * ENTRY_DWORDS;
        for (i, &w) in entry.iter().enumerate() {
            if i != ENTRY_VALID {
                write(at + i, w);
            }
        }
        store_fence();
        write(at + ENTRY_VALID, entry[ENTRY_VALID]);
        store_fence();
        self.count += 1;
        write(0, self.count);
        true
    }
}

/// Orders earlier stores (write-combined ones too) before later ones.
fn store_fence() {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe { std::arch::x86_64::_mm_sfence() };
    std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
}

/// The status words of a translation: code, dword, records, then one nonzero word for each
/// branch the CP takes on it (COND_EXEC): ok, refused.
pub fn status(result: &Result<Vec<u32>, Refusal>) -> [u32; 5] {
    match result {
        Ok(words) => [0, 0, (words.len() / HOST_RECORD) as u32, 1, 0],
        Err(r) => { let (code, at) = r.code(); [code, at, 0, 0, 1] }
    }
}

/// The words of the dumped list at `DS_GPU_LIST_DUMP` (a file of little-endian dwords), when set.
#[cfg(test)]
fn dumped() -> Option<Vec<u32>> {
    let bytes = std::fs::read(std::env::var("DS_GPU_LIST_DUMP").ok()?).ok()?;
    Some(bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    const RETURN: u64 = 0x10_f4d8_04e0;
    const BLOCK: u64 = 0x10_644b_8d50;

    fn load(va: u64, pairs: u32) -> [u32; 4] {
        [0xc002_6300, va as u32, (va >> 32) as u32, pairs]
    }

    fn record(n: u32) -> Vec<u32> {
        let mut w = Vec::new();
        w.extend(load(BLOCK, 10));
        w.extend(load(0x14_05a2_8400 + u64::from(n) * 0x2e0, 10));
        w.extend([0xc004_7600, 0x240, n, 0, 0, 0x1_0000]);
        w.extend([0xc001_1602, n * 16, 0x8041]);
        w
    }

    fn tail(target: u64) -> Vec<u32> {
        vec![0xc00c_3f00, 1, 0x27d0_0000, 0x14, 0, 0, 0, 0, target as u32, (target >> 32) as u32, 4, 0, 0, 0]
    }

    /// The pair blocks (not dumped): the shared one sets the program, the per-record one the rest.
    fn pairs(va: u64, count: u32) -> Option<Vec<(u32, u32)>> {
        assert_eq!(count, 10);
        if va == BLOCK {
            Some(vec![(PGM_LO, 0x0807_1be0), (PGM_HI, 0), (RSRC1, 0x402c_0041), (RSRC2, 0x90),
                (0x207, 64), (0x208, 1), (0x209, 1), (RSRC3, 0), (RESOURCE_LIMITS, 0), (0x244, 7)])
        } else {
            Some((0..10).map(|i| (0x245 + i, i)).collect())
        }
    }

    /// The pair blocks with the shared one not setting user data 4 (the caller's must).
    fn pairs_without_4(va: u64, count: u32) -> Option<Vec<(u32, u32)>> {
        let mut p = pairs(va, count)?;
        if va == BLOCK {
            p.retain(|&(reg, _)| reg != 0x244);
            p.push((RESOURCE_LIMITS, 0));
        }
        Some(p)
    }

    fn translate_with(words: &[u32], readable: &dyn Fn(u64, u64) -> bool, programs: &dyn Fn(u64, u32, u32, bool) -> Option<HostProgram>) -> Result<Vec<(GuestDispatch, HostProgram)>, Refusal> {
        translate(words, &Inputs { return_va: RETURN, user_in: [None; 16], readable, pairs: &pairs, programs })
    }

    fn placed(va: u64, _: u32, _: u32, wave32: bool) -> Option<HostProgram> {
        (va == 0x8_071b_e000 && wave32).then_some(HostProgram { va: 0x8000_0000, rsrc1: 1, rsrc2: 2 })
    }

    fn list(records: u32) -> Vec<u32> {
        let mut w: Vec<u32> = (0..records).flat_map(record).collect();
        w.extend(tail(RETURN));
        w.resize(w.len() + 40, 0xffff_1000);
        w
    }

    #[test]
    fn a_list_of_records_becomes_its_dispatches() {
        let out = translate_with(&list(101), &|_, _| true, &placed).unwrap();
        assert_eq!(out.len(), 101);
        let (d, host) = &out[3];
        assert_eq!((d.program, d.threads, d.args_offset, d.initiator), (0x8_071b_e000, [64, 1, 1], 48, 0x8041));
        assert_eq!(&d.user[..6], &[3, 0, 0, 0x1_0000, 7, 0]);
        assert_eq!(host.va, 0x8000_0000);
    }

    #[test]
    fn anything_outside_the_whitelist_refuses_at_its_dword() {
        let mut w = list(3);
        w.insert(17, 0xc000_4600); // EVENT_WRITE between records
        w.insert(18, 0);
        assert_eq!(translate_with(&w, &|_, _| true, &placed), Err(Refusal::Opcode { at: 17, op: 0x46 }));
        // A program not placed.
        assert_eq!(translate_with(&list(2), &|_, _| true, &|_, _, _, _| None), Err(Refusal::Program { at: 14, va: 0x8_071b_e000 }));
        // A SET_SH_REG past the compute registers (0x2e00 + 0x300: not ours).
        let mut w = list(1);
        w[9] = 0x300;
        assert!(matches!(translate_with(&w, &|_, _| true, &placed), Err(Refusal::Register { at: 8, .. })));
        // A source not live, or shadowed.
        assert_eq!(translate_with(&list(1), &|va, _| va != BLOCK, &placed), Err(Refusal::Source { at: 0, va: BLOCK }));
        // An initiator with a bit outside the set (ORDERED_APPEND_ENBL).
        let mut w = list(1);
        w[16] |= 1 << 3;
        assert!(matches!(translate_with(&w, &|_, _| true, &placed), Err(Refusal::Initiator { at: 14, .. })));
    }

    /// CODEX 08:01: user data the list does not set comes from the caller, or the dispatch
    /// refuses (RSRC2 0x90: eight user SGPRs read).
    #[test]
    fn user_data_not_set_in_the_list_comes_from_the_caller_or_refuses() {
        let w = list(2);
        let with = |user_in| translate(&w, &Inputs { return_va: RETURN, user_in, readable: &|_, _| true, pairs: &pairs_without_4, programs: &placed });
        assert_eq!(with([None; 16]), Err(Refusal::Unset { at: 14 }));
        let mut known = [None; 16];
        known[4] = Some(0x77);
        let out = with(known).unwrap();
        assert_eq!(out[1].0.user[4], 0x77);
    }

    /// The host list: one fixed-length record per dispatch, holding the placed program, the
    /// guest's user data and thread counts, the args address and the initiator.
    #[test]
    fn each_dispatch_becomes_a_host_record_of_fixed_length() {
        let out = translate_with(&list(5), &|_, _| true, &placed).unwrap();
        let words = host_list(&out, 0x20_0000_0000);
        assert_eq!(words.len(), 5 * HOST_RECORD);
        let r3 = &words[3 * HOST_RECORD..4 * HOST_RECORD];
        // The program, as SET_SH_REG COMPUTE_PGM_LO/HI.
        assert!(r3.windows(2).any(|w| w == [0x8000_0000u32 >> 8, 0]));
        // The args address (record 3: offset 48) and the initiator at the end.
        let args = 0x20_0000_0000u64 + 48;
        assert!(r3.windows(2).any(|w| w == [args as u32, (args >> 32) as u32]));
        assert_eq!(r3[HOST_RECORD - 1], 0x8041 | 4);
        // Records differ only where the guest's do.
        let r2 = &words[2 * HOST_RECORD..3 * HOST_RECORD];
        assert!(r2.iter().zip(r3).filter(|(a, b)| a != b).count() <= 4);
        // Padded to the IB's size with one NOP, or refused when the records do not fit.
        let padded = host_list_padded(&out, 0x20_0000_0000, 8 * HOST_RECORD).unwrap();
        assert_eq!(padded.len(), 8 * HOST_RECORD);
        assert_eq!(padded[5 * HOST_RECORD] >> 16 & 0x3fff, (3 * HOST_RECORD - 2) as u32);
        assert_eq!(host_list_padded(&out, 0, 5 * HOST_RECORD + 1).unwrap()[5 * HOST_RECORD], 0xffff_1000);
        assert_eq!(host_list_padded(&out, 0, 4 * HOST_RECORD), None);
    }

    /// The template and its lanes give exactly the encoder's words for real dispatches.
    #[test]
    fn the_record_template_and_its_lanes_give_the_encoders_words() {
        let out = translate_with(&list(4), &|_, _| true, &placed).unwrap();
        let (template, map) = host_template();
        assert_eq!(template.len(), HOST_RECORD);
        assert_eq!(map.iter().filter(|&&m| m != u32::MAX).count(), 16 + 2 + 2 + 3 + 2 + 1);
        let args_base = 0x12_3456_7000;
        let mut words = Vec::new();
        for (d, host) in &out {
            let mut lanes = [0u32; 32];
            lanes[..16].copy_from_slice(&d.user);
            lanes[16] = (host.va >> 8) as u32;
            lanes[17] = (host.va >> 40) as u32;
            (lanes[18], lanes[19]) = (host.rsrc1, host.rsrc2);
            lanes[21..24].copy_from_slice(&d.threads);
            let args = args_base + u64::from(d.args_offset);
            (lanes[25], lanes[26], lanes[27]) = (args as u32, (args >> 32) as u32, d.initiator | 4);
            words.extend(template.iter().zip(&map).map(|(&t, &m)| if m == u32::MAX { t } else { lanes[m as usize] }));
        }
        assert_eq!(words, host_list(&out, args_base));
        let slots = reg_slots();
        assert_eq!((slots[0x40], slots[0x4f], slots[0x0c], slots[0x13], slots[0x09], slots[0x15], slots[0x0a]), (0, 15, 16, 19, 23, 24, 0xff));
    }

    /// R2 08:46 (3): an entry's valid word is written after all its other words, and the count
    /// after that; a reader stopping anywhere in between sees the entry whole or not at all.
    #[test]
    fn a_program_entry_is_valid_only_once_whole() {
        let host = HostProgram { va: 0x9_1234_5600, rsrc1: 1, rsrc2: 2 };
        let entry = program_entry(0x8_071b_e000, 0x402c_0041, 0x90, true, host);
        assert_eq!(entry[ENTRY_VALID], 1);
        let mut table = ProgramTable { count: 0, capacity: 2 };
        let mut order = Vec::new();
        assert!(table.append(entry, &mut |at, w| order.push((at, w))));
        let valid = order.iter().position(|&(at, _)| at == 1 + ENTRY_VALID).unwrap();
        assert!(order[..valid].iter().all(|&(at, _)| (1..1 + ENTRY_DWORDS).contains(&at) && at != 1 + ENTRY_VALID));
        assert_eq!(valid, ENTRY_DWORDS - 1);
        assert_eq!(order.last(), Some(&(0, 1)));
        assert!(table.append(entry, &mut |_, _| {}));
        assert!(!table.append(entry, &mut |_, _| {}), "full");
    }

    /// The pass's order: a parse refusal before a program not placed, that before capacity.
    #[test]
    fn the_host_translation_refuses_in_the_passs_order() {
        let inputs = |programs: &'static dyn Fn(u64, u32, u32, bool) -> Option<HostProgram>| Inputs {
            return_va: RETURN, user_in: [None; 16], readable: &|_, _| true, pairs: &pairs, programs };
        let ok = translate_host(&list(3), &inputs(&placed), 0, 4 * HOST_RECORD).unwrap();
        assert_eq!((ok.len(), status(&Ok(ok.clone()))), (3 * HOST_RECORD + 1, [0, 0, 3, 1, 0]));
        assert_eq!(translate_host(&list(3), &inputs(&|_, _, _, _| None), 0, 4 * HOST_RECORD), Err(Refusal::Program { at: 14, va: 0x8_071b_e000 }));
        let mut w = list(3);
        w[42] = 0xc000_4600; // record 2's SET_SH_REG: after the first program, before the tail
        assert_eq!(translate_host(&w, &inputs(&|_, _, _, _| None), 0, 4 * HOST_RECORD).unwrap_err().code(), (1, 42));
        assert_eq!(translate_host(&list(3), &inputs(&placed), 0, 2 * HOST_RECORD), Err(Refusal::Capacity));
        assert_eq!(translate_host(&list(3), &inputs(&placed), 0, 3 * HOST_RECORD).unwrap().len(), 3 * HOST_RECORD);
    }

    #[test]
    fn the_pass_lifts_when_a_bridge_is_present() {
        let Ok(path) = std::env::var("DS_NATIVE_ACO") else { return };
        let bridge = crate::program::aco::Bridge::load(&path).unwrap();
        let lifted = bridge.lift_wave(crate::device::GfxLevel::Gfx12, 64, PASS, Some(PASS_RSRC2), 0).unwrap();
        assert!(!lifted.code.is_empty());
    }

/// The pass on the GPU against `translate_host`, word for word and status for status: a list of
    /// records whose pair blocks, register slots, program table, live ranges, record template and
    /// parameters sit in one buffer; then the same list broken each way the pass refuses.
    #[test]
    #[ignore = "native AMD GPU under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_the_pass_writes_what_the_model_gives() {
        use std::sync::Arc;
        use std::time::Duration;
        let dev = Arc::new(crate::device::Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let program = crate::program::aco::bridge().unwrap().lift(gfx, PASS, Some(PASS_RSRC2), 0).unwrap();
        let code = crate::queue::GpuBuf::shader_data(&dev, 64 << 10, true).unwrap();
        code.write(0, &program.code.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>());
        let mem = crate::queue::GpuBuf::shader_data(&dev, 1 << 20, false).unwrap();
        let mut queue = crate::queue::Queue::new(&dev, crate::sync::QueueId(0), crate::queue::Engine::Gfx).unwrap();
        // Offsets in `mem`.
        let (list_at, blocks_at, slots_at, programs_at, ranges_at, template_at, map_at, params_at, status_at, out_at) =
            (0u64, 0x2_0000u64, 0x3_0000u64, 0x3_1000u64, 0x3_2000u64, 0x3_3000u64, 0x3_4000u64, 0x3_5000u64, 0x3_6000u64, 0x4_0000u64);
        let shared = mem.va + blocks_at;
        let own = |n: u32| mem.va + blocks_at + 0x100 + u64::from(n) * 0x60;
        // (A packet's address has 48 bits; these buffers are in the sign-extended high range.)
        let ret = mem.va + 0x1_0000;
        let args_base = 0x7_0000_0000u64;
        let guest_pgm = 0x8_071b_e000u64;
        let host = HostProgram { va: 0x9_1234_5600, rsrc1: 0x1111, rsrc2: 0x0090 };
        let mut blocks = vec![0u32; 0x4000];
        let mut put_pairs = |va: u64, pairs: &[(u32, u32)]| {
            let i = ((va - mem.va - blocks_at) / 4) as usize;
            for (k, &(r, v)) in pairs.iter().enumerate() { blocks[i + 2 * k] = r; blocks[i + 2 * k + 1] = v; }
        };
        put_pairs(shared, &[(PGM_LO, (guest_pgm >> 8) as u32), (PGM_HI, 0), (RSRC1, 0x402c_0041), (RSRC2, 0x90),
            (0x207, 64), (0x208, 1), (0x209, 1), (RSRC3, 0), (RESOURCE_LIMITS, 0), (0x244, 7)]);
        for n in 0..8 {
            put_pairs(own(n), &(0..10).map(|i| (0x245 + i, n * 100 + i)).collect::<Vec<_>>());
        }
        let record = |n: u32| {
            let mut w = Vec::new();
            w.extend(load(shared, 10));
            w.extend(load(own(n), 10));
            w.extend([0xc004_7600, 0x240, n, 0, 0, 0x1_0000]);
            w.extend([0xc001_1602, n * 16, 0x8041]);
            w
        };
        let good = |records: u32| {
            let mut w: Vec<u32> = (0..records).flat_map(record).collect();
            w.extend(tail(ret));
            w.resize(w.len() + 9, 0xffff_1000);
            w
        };
        let (template, map) = host_template();
        let words_of = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        let mut run = |words: &[u32], placed_too: bool, live: bool, capacity: u32, ok: bool| {
            let ranges: Vec<(u64, u64)> = if live { vec![(mem.va, mem.va + (1 << 20))] } else { vec![] };
            let mut table = vec![0u32; 1 + ENTRY_DWORDS];
            if placed_too {
                let mut t = ProgramTable { count: 0, capacity: 1 };
                t.append(program_entry(guest_pgm, 0x402c_0041, 0x90, true, host), &mut |at, w| table[at] = w);
            } else {
                // (A torn entry: whole but for its valid word, and counted: still not the pass's.)
                let mut e = program_entry(guest_pgm, 0x402c_0041, 0x90, true, host);
                e[ENTRY_VALID] = 0;
                table = std::iter::once(1).chain(e).collect();
            }
            mem.write(list_at, &words_of(words));
            mem.write(blocks_at, &words_of(&blocks));
            mem.write(slots_at, &words_of(&reg_slots()));
            mem.write(programs_at, &words_of(&table));
            mem.write(ranges_at, &words_of(&ranges.iter().flat_map(|&(a, b)| [a as u32, (a >> 32) as u32, b as u32, (b >> 32) as u32]).collect::<Vec<_>>()));
            mem.write(template_at, &words_of(&template));
            mem.write(map_at, &words_of(&map));
            mem.write(status_at, &words_of(&[0xdead; 5]));
            mem.write(out_at, &vec![0xee; capacity as usize * 4 + 64]);
            let va = |off: u64| [(mem.va + off) as u32, ((mem.va + off) >> 32) as u32];
            let mut params = Vec::new();
            for off in [list_at] { params.extend(va(off)); }
            params.extend([ret as u32, (ret >> 32) as u32]);
            for off in [slots_at, programs_at, ranges_at, out_at, template_at, map_at, status_at] { params.extend(va(off)); }
            params.extend([args_base as u32, (args_base >> 32) as u32]);
            params.extend([words.len() as u32, 0, 0, ranges.len() as u32, capacity]);
            params.extend([0u32; 16]);
            mem.write(params_at, &words_of(&params));
            let mut ib = crate::pm4::Ib::for_ring(gfx.is_gfx12(), false);
            ib.acquire_inv();
            ib.dispatch(&crate::pm4::Dispatch {
                code_va: code.va, rsrc1: ((program.vgprs.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
                rsrc2: PASS_RSRC2, rsrc3: 0, tmpring: 0, initiator: 1, threads: [64, 1, 1], groups: [1, 1, 1],
                user: va(params_at).to_vec(),
            });
            ib.cs_partial_flush();
            ib.acquire_inv();
            let t = queue.submit(&mut ib, &[], 0).unwrap();
            assert!(queue.wait(t.seq, Duration::from_secs(5)).unwrap(), "the pass did not finish");
            assert!(dev.new_fault().is_none());
            let read = |off: u64, n: usize| (0..n).map(|i| {
                let d = mem.read_u64(off + 4 * i as u64 & !7);
                if (off + 4 * i as u64) % 8 == 0 { d as u32 } else { (d >> 32) as u32 }
            }).collect::<Vec<u32>>();
            let got = read(status_at, 5);
            // The model with the same tables.
            let readable = |va: u64, bytes: u64| ranges.iter().any(|&(a, b)| a <= va && va + bytes <= b);
            let pairs = |va: u64, count: u32| {
                let i = ((va.checked_sub(mem.va + blocks_at)?) / 4) as usize;
                Some((0..count as usize).map(|k| (blocks[i + 2 * k], blocks[i + 2 * k + 1])).collect())
            };
            let programs = |va: u64, r1: u32, r2: u32, w32: bool| (placed_too && va == guest_pgm && r1 == 0x402c_0041 && r2 == 0x90 && w32).then_some(host);
            let inputs = Inputs { return_va: ret, user_in: [Some(0); 16], readable: &readable, pairs: &pairs, programs: &programs };
            let model = translate_host(words, &inputs, args_base, capacity as usize);
            assert_eq!(got, status(&model), "status");
            assert_eq!(model.is_ok(), ok, "a list meant to be {} was {model:?}", if ok { "ok" } else { "refused" });
            if let Ok(expected) = model {
                assert_eq!(read(out_at, expected.len()), expected, "host words");
            }
        };
        let cap = 16 * HOST_RECORD as u32;
        run(&good(5), true, true, cap, true);
        run(&good(1), true, true, HOST_RECORD as u32 + 1, true);
        run(&good(3), true, true, 3 * HOST_RECORD as u32, true);
        run(&good(3), true, true, 2 * HOST_RECORD as u32, false); // capacity
        run(&good(3), false, true, cap, false); // program not placed
        run(&good(3), true, false, cap, false); // source not live
        let mut w = good(3);
        w[42] = 0xc000_4600; // an opcode outside the set
        run(&w, true, true, cap, false);
        let mut w = good(2);
        w[16] |= 1 << 3; // an initiator bit outside the set
        run(&w, true, true, cap, false);
        let mut w = good(2);
        w[9] = 0x300; // a register outside the set
        run(&w, true, true, cap, false);
        let mut w = good(2);
        let at = w.len() - 9 - 14 + 9;
        w[at] ^= 4; // the tail returns elsewhere
        run(&w, true, true, cap, false);
        let w: Vec<u32> = (0..2).flat_map(record).collect();
        run(&w, true, true, cap, false); // no tail
    }

/// GPU-SIDE-CP (a) + (b) end to end, R2 08:46: a list the GPU writes in the same submission
    /// (a CP copy from staging: at submit the list's memory is junk), GR's size (41,970 dwords,
    /// so the pass is long), the pass, then the CP's choice on its status behind a CS partial
    /// flush, an acquire and PFP_SYNC_ME: the host list as a called IB when ok; when refused, a
    /// wait on a label the CPU writes once it has read the status and built the list itself (here
    /// with the program placed at 'retire'), then that IB. Every record's dispatch must store its
    /// own user data, in both arms.
    #[test]
    #[ignore = "native AMD GPU under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_a_list_the_gpu_writes_runs_on_the_host_list_or_the_cpu_path() {
        gpu_list_end_to_end(false);
    }

    /// The same, ok arm only and nothing that waits on the CPU, with probes that tell its parts
    /// apart: (a) the record program dispatched directly, (b) an unconditional call of a one-packet
    /// IB, (c) COND_EXEC on the ok word and on the refused word, (d) the host list read back.
    #[test]
    #[ignore = "native AMD GPU under gpu.lock with DS_NATIVE_ACO"]
    fn gpu_list_probes() {
        gpu_list_end_to_end(true);
    }

    fn gpu_list_end_to_end(probe: bool) {
        use crate::queue::GpuBuf;
        use std::sync::Arc;
        use std::time::{Duration, Instant};
        // The host program of every record: user 0:1 the results, 2 the record, 5 its value.
        const WRITER: &str = "\
s_lshl_b32 s8, s2, 2
v_mov_b32_e32 v0, s8
v_mov_b32_e32 v1, s5
global_store_dword v0, v1, s[0:1]
s_endpgm
";
        let dev = Arc::new(crate::device::Device::open_owned(128).unwrap());
        let gfx = dev.info.gfx.unwrap();
        let bridge = crate::program::aco::bridge().unwrap();
        let pass = bridge.lift(gfx, PASS, Some(PASS_RSRC2), 0).unwrap();
        let writer = bridge.lift_wave(gfx, 32, WRITER, Some(8 << 1), 0).unwrap();
        let code = GpuBuf::shader_data(&dev, 64 << 10, true).unwrap();
        let bytes = |v: &[u32]| v.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<u8>>();
        code.write(0, &bytes(&pass.code));
        code.write(0x8000, &bytes(&writer.code));
        let mem = GpuBuf::shader_data(&dev, 1 << 20, false).unwrap();
        let staging = GpuBuf::shader_data(&dev, 256 << 10, false).unwrap();
        // The host list and the CPU path's list are fetched by the CP as IBs: executable
        // mappings only (a CPF permission fault and a GPU reset otherwise, 08:49Z).
        let lists = GpuBuf::shader_data(&dev, 0x4_0000, true).unwrap();
        let out_va = lists.va;
        let (list_at, blocks_at, slots_at, programs_at, ranges_at, template_at, map_at, params_at, status_at, label_at, results_at, args_at) =
            (0u64, 0x3_0000u64, 0x3_8000u64, 0x3_8400u64, 0x3_8800u64, 0x3_8c00u64, 0x3_9000u64, 0x3_9400u64, 0x3_9800u64, 0x3_9900u64, 0x3_a000u64, 0x3_b000u64);
        let at = |off: u64| mem.va + off;
        let records = 100u32;
        let capacity = 128 * HOST_RECORD as u32;
        let (shared, own) = (at(blocks_at), |n: u32| at(blocks_at) + 0x100 + u64::from(n) * 0x60);
        let ret = at(0x2f000);
        let guest_pgm = 0x8_071b_e000u64;
        let host = HostProgram { va: code.va + 0x8000, rsrc1: ((writer.vgprs.max(1) - 1) / 8) | (0xc0 << 12) | (1 << 25), rsrc2: 8 << 1 };
        let mut blocks = vec![0u32; 0x2000];
        let mut put = |va: u64, pairs: &[(u32, u32)]| {
            let i = ((va - at(blocks_at)) / 4) as usize;
            for (k, &(r, v)) in pairs.iter().enumerate() { (blocks[i + 2 * k], blocks[i + 2 * k + 1]) = (r, v); }
        };
        put(shared, &[(PGM_LO, (guest_pgm >> 8) as u32), (PGM_HI, 0), (RSRC1, 0x402c_0041), (RSRC2, 0x90),
            (0x207, 32), (0x208, 1), (0x209, 1), (RSRC3, 0), (RESOURCE_LIMITS, 0), (0x244, 7)]);
        for n in 0..records {
            put(own(n), &(0..10).map(|i| (0x245 + i, n * 100 + i)).collect::<Vec<_>>());
        }
        let res = at(results_at);
        let mut list: Vec<u32> = (0..records).flat_map(|n| {
            let mut w = Vec::new();
            w.extend(load(shared, 10));
            w.extend(load(own(n), 10));
            w.extend([0xc004_7600, 0x240, res as u32, (res >> 32) as u32, n, 0x1_0000]);
            w.extend([0xc001_1602, n * 16, 0x8041]);
            w
        }).collect();
        list.extend(tail(ret));
        list.resize(41_970, 0xffff_1000);
        let (template, map) = host_template();
        let mut entry = vec![0u32; 1 + ENTRY_DWORDS];
        ProgramTable { count: 0, capacity: 1 }.append(program_entry(guest_pgm, 0x402c_0041, 0x90, true, host), &mut |at, w| entry[at] = w);
        let (lo, hi) = (mem.va, mem.va + (1 << 20));
        let live = [lo as u32, (lo >> 32) as u32, hi as u32, (hi >> 32) as u32];
        let args: Vec<u32> = (0..records).flat_map(|_| [1, 1, 1, 0]).collect();
        let mut queue = crate::queue::Queue::new(&dev, crate::sync::QueueId(0), crate::queue::Engine::Gfx).unwrap();
        let read = |off: u64, n: usize| (0..n).map(|i| {
            let a = off + 4 * i as u64;
            let d = mem.read_u64(a & !7);
            if a % 8 == 0 { d as u32 } else { (d >> 32) as u32 }
        }).collect::<Vec<u32>>();
        let probe_at = 0x3_c000u64;
        for placed in if probe { vec![true] } else { vec![true, false] } {
            mem.write(probe_at, &bytes(&[0; 8]));
            staging.write(0, &bytes(&list));
            mem.write(list_at, &vec![0xee; list.len() * 4]);
            mem.write(blocks_at, &bytes(&blocks));
            mem.write(slots_at, &bytes(&reg_slots()));
            mem.write(programs_at, &bytes(if placed { &entry } else { &[0] }));
            mem.write(ranges_at, &bytes(&live));
            mem.write(template_at, &bytes(&template));
            mem.write(map_at, &bytes(&map));
            mem.write(status_at, &bytes(&[0xdead; 5]));
            mem.write(label_at, &bytes(&[0, 0]));
            mem.write(results_at, &vec![0xff; 4 * records as usize]);
            mem.write(args_at, &bytes(&args));
            lists.write(0x2_0000, &bytes(&vec![0xffff_1000; capacity as usize]));
            let two = |off: u64| [at(off) as u32, (at(off) >> 32) as u32];
            let mut params = Vec::new();
            params.extend(two(list_at));
            params.extend([ret as u32, (ret >> 32) as u32]);
            for off in [slots_at, programs_at, ranges_at] { params.extend(two(off)); }
            params.extend([out_va as u32, (out_va >> 32) as u32]);
            for off in [template_at, map_at, status_at, args_at] { params.extend(two(off)); }
            params.extend([list.len() as u32, 0, 0, 1, capacity]);
            params.extend([0u32; 16]);
            mem.write(params_at, &bytes(&params));
            let mut ib = crate::pm4::Ib::for_ring(gfx.is_gfx12(), false);
            ib.acquire_inv();
            // The guest's writer: the list exists only once this runs.
            ib.dma_copy(staging.va, at(list_at), list.len() as u64 * 4);
            ib.cs_partial_flush();
            ib.acquire_inv();
            ib.dispatch(&crate::pm4::Dispatch {
                code_va: code.va, rsrc1: ((pass.vgprs.max(1) - 1) / 4) | (0xc0 << 12) | (1 << 25),
                rsrc2: PASS_RSRC2, rsrc3: 0, tmpring: 0, initiator: 1, threads: [64, 1, 1], groups: [1, 1, 1],
                user: two(params_at).to_vec(),
            });
            ib.cs_partial_flush();
            ib.acquire_inv();
            ib.pfp_sync_me();
            if probe {
                // (a) The record program, directly: probe[0] = 4242.
                let p = at(probe_at);
                let mut user = vec![p as u32, (p >> 32) as u32, 0, 0, 0, 4242, 0, 0];
                user.resize(8, 0);
                ib.dispatch(&crate::pm4::Dispatch { code_va: host.va, rsrc1: host.rsrc1, rsrc2: host.rsrc2, rsrc3: 0,
                    threads: [32, 1, 1], groups: [1, 1, 1], tmpring: 0, user, initiator: 0x8041 });
                // (b) A called one-packet IB: probe[1] = 0xb0b.
                let mut small = crate::pm4::Ib::for_ring(gfx.is_gfx12(), false);
                small.write_data(p + 4, &[0xb0b]);
                small.pad(8);
                lists.write(0x3_0000, &bytes(&small.w));
                ib.call(lists.ib_target(0x3_0000, small.w.len() as u64).unwrap());
                // (c) COND_EXEC: probe[2] = 0xc0c on the ok word, probe[3] stays 0 on the refused one.
                ib.cond_exec(at(status_at + 12), 5);
                ib.write_data(p + 8, &[0xc0c]);
                ib.cond_exec(at(status_at + 16), 5);
                ib.write_data(p + 12, &[0xd0d]);
                ib.cs_partial_flush();
                ib.acquire_inv();
            }
            ib.cond_exec(at(status_at + 12), 4);
            ib.call(lists.ib_target(0, u64::from(capacity)).unwrap());
            if !probe {
                ib.cond_exec(at(status_at + 16), 7 + 4);
                ib.wait_mem(at(label_at), 1, !0, crate::pm4::Cmp::Equal);
                ib.call(lists.ib_target(0x2_0000, u64::from(capacity)).unwrap());
            }
            ib.cs_partial_flush();
            ib.acquire_inv();
            // (R2 09:05: the label is written before submit, so no CPU-side bug can leave the GPU
            // waiting. The CPU path's list is built from the staged words, as the CPU would
            // from the written list: this proves the CP's refused branch and the call, not the
            // wait's timing.)
            if !probe {
                if !placed {
                    let readable = |va: u64, n: u64| mem.va <= va && va + n <= mem.va + (1 << 20);
                    let pairs = |va: u64, count: u32| {
                        let i = (va.checked_sub(at(blocks_at))? / 4) as usize;
                        Some((0..count as usize).map(|k| (blocks[i + 2 * k], blocks[i + 2 * k + 1])).collect())
                    };
                    let program = |va: u64, r1: u32, r2: u32, w32: bool| (va == guest_pgm && r1 == 0x402c_0041 && r2 == 0x90 && w32).then_some(host);
                    let cpu = Inputs { return_va: ret, user_in: [None; 16], readable: &readable, pairs: &pairs, programs: &program };
                    lists.write(0x2_0000, &bytes(&translate_host(&list, &cpu, at(args_at), capacity as usize).unwrap()));
                }
                mem.write(label_at, &bytes(&[1]));
            }
            let start = Instant::now();
            let t = queue.submit(&mut ib, &[], 0).unwrap();
            // The CPU path: it learns of a refusal from the status, translates the list (now
            // written) with the program placed, and lets the GPU go on.
            let got = loop {
                let s = read(status_at, 5);
                if s[0] != 0xdead { break s; }
                if start.elapsed() > Duration::from_secs(5) {
                    mem.write(label_at, &bytes(&[1])); // (never leave the GPU waiting)
                    panic!("no status");
                }
                std::thread::yield_now();
            };
            let pass_ms = start.elapsed().as_secs_f64() * 1e3;
            let readable = |va: u64, n: u64| lo <= va && va + n <= hi;
            let pairs = |va: u64, count: u32| {
                let i = (va.checked_sub(at(blocks_at))? / 4) as usize;
                Some((0..count as usize).map(|k| (blocks[i + 2 * k], blocks[i + 2 * k + 1])).collect())
            };
            let program = |va: u64, r1: u32, r2: u32, w32: bool| (va == guest_pgm && r1 == 0x402c_0041 && r2 == 0x90 && w32).then_some(host);
            let none = |_: u64, _: u32, _: u32, _: bool| None;
            let gpu_inputs = Inputs { return_va: ret, user_in: [None; 16], readable: &readable, pairs: &pairs, programs: if placed { &program } else { &none } };
            let expected = status(&translate_host(&list, &gpu_inputs, at(args_at), capacity as usize));
            let _ = &program;
            assert_eq!(got, expected, "status");
            // (A list meant to run must not pass as a refusal both sides agree on.)
            assert_eq!(got[..2], if placed { [0, 0] } else { [7, 14] }, "status {got:?}");
            if !placed {
                assert_eq!(got[..2], [7, 14]);
            }
            assert!(queue.wait(t.seq, Duration::from_secs(5)).unwrap(), "the submission did not finish");
            assert!(dev.new_fault().is_none());
            if probe {
                let probes = read(probe_at, 4);
                let host_words: Vec<u32> = (0..HOST_RECORD as u64 + 2).map(|i| {
                    let d = lists.read_u64(4 * i & !7);
                    if i % 2 == 0 { d as u32 } else { (d >> 32) as u32 }
                }).collect();
                let model = translate_host(&list, &gpu_inputs, at(args_at), capacity as usize).unwrap();
                eprintln!("probes (a) program {} (b) call {:#x} (c) ok {:#x} refused {:#x}", probes[0], probes[1], probes[2], probes[3]);
                eprintln!("(d) first record as the model: {}", host_words[..HOST_RECORD] == model[..HOST_RECORD]);
                eprintln!("    host  {:08x?}", &host_words[..HOST_RECORD]);
                eprintln!("    model {:08x?}", &model[..HOST_RECORD]);
            }
            let results = read(results_at, records as usize);
            assert_eq!(results, (0..records).map(|n| n * 100).collect::<Vec<_>>(), "placed {placed}");
            eprintln!("placed {placed}: status {got:?} after {pass_ms:.2} ms");
        }
    }

    /// Addresses in the sign-extended high range (where host buffers live) parse as the VM
    /// takes them: a packet carries 48 bits.
    #[test]
    fn a_packet_address_is_48_bits_sign_extended() {
        assert_eq!(canonical(0x8001_0002_0000), 0xffff_8001_0002_0000);
        assert_eq!(canonical(0x10_644b_8d50), 0x10_644b_8d50);
        let high = 0xffff_8001_0002_0000u64;
        let mut w = list(1);
        w[1..3].copy_from_slice(&[high as u32, (high >> 32) as u32]);
        let seen = std::cell::Cell::new(0);
        let readable = |va: u64, _: u64| { if seen.get() == 0 { seen.set(va); } true };
        let _ = translate(&w, &Inputs { return_va: RETURN, user_in: [None; 16], readable: &readable, pairs: &pairs, programs: &placed });
        assert_eq!(seen.get(), high);
    }

    #[test]
    fn the_list_must_end_by_returning_to_its_caller() {
        let mut w: Vec<u32> = record(0);
        w.extend(tail(RETURN + 4));
        assert_eq!(translate_with(&w, &|_, _| true, &placed), Err(Refusal::Tail { at: 17 }));
        let mut w: Vec<u32> = record(0);
        w.extend(tail(RETURN));
        w.extend(record(1));
        assert_eq!(translate_with(&w, &|_, _| true, &placed), Err(Refusal::Tail { at: 17 }));
        assert_eq!(translate_with(&record(0), &|_, _| true, &placed), Err(Refusal::NoTail));
    }

    /// With DS_GPU_LIST_DUMP (a dumped list; guest data stays local) and DS_GPU_LIST_RETURN (hex):
    /// the real list parses to its records, the pair blocks taken as above.
    #[test]
    fn a_dumped_list_parses_when_present() {
        let Some(words) = dumped() else { return };
        let Some(ret) = std::env::var("DS_GPU_LIST_RETURN").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()) else { return };
        let any_block = |_: u64, count: u32| pairs(BLOCK, count);
        // (The pair blocks were not dumped: the caller's user data stands for what they set.)
        let out = parse(&words, &Inputs { return_va: ret, user_in: [Some(0); 16], readable: &|_, _| true, pairs: &any_block, programs: &|_, _, _, _| None }).unwrap();
        let expected = std::env::var("DS_GPU_LIST_RECORDS").ok().and_then(|v| v.parse().ok());
        assert!(expected.is_none_or(|n: usize| n == out.len()), "{} records", out.len());
        assert!(out.iter().all(|d| d.initiator == 0x8041), "initiators");
        eprintln!("dumped list: {} dispatches", out.len());
    }
}
