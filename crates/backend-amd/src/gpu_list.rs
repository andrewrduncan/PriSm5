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
                let va = u64::from(body[0]) | u64::from(body[1] & 0xffff) << 32;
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
                let target = u64::from(body[7]) | u64::from(body[8] & 0xffff) << 32;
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
