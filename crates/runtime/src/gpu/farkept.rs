//! The kept form of a program linked with functions far away (`link_calls`). Its name covers the
//! program's code and theirs, so the program's own words never answer to it and the preparation
//! before play could not make it (GTA VI: seven compute programs, one of them in the first frame
//! of the opening film). Kept are the words of all of them and which call goes where; the name is
//! worked out from these again wherever the form is read, as a plain program's is.
//!
//! Only programs whose calls were all replaced by their functions (`rdna::pcflow::inline_calls`),
//! and none with a function within reach: that one's address is part of the name.

use parking_lot::Mutex;
use std::collections::HashMap;

/// The first words of a form: no program begins so (the first is no instruction).
const MAGIC: [u32; 2] = [0xFFFF_4C46, 0x3130_5246];
/// As the stored code files take (`precompile::parse_codes`).
const MOST_WORDS: usize = 1 << 18;
/// What the name of a program with its functions put in differs by from the linked one's.
pub(super) const IN_PLACE: u64 = 0x1A11_ED0C_A115_0001;

/// A form taken apart.
pub(in crate::gpu) struct Far<'a> {
    main: &'a [u32],
    proven: bool,
    wave64: bool,
    functions: Vec<&'a [u32]>,
    /// Each call: its pc and the function's number.
    calls: Vec<(u32, u32)>,
    pub own: u64,
}

/// One more function in a name, and one more call (`link_calls` names programs by the same two).
pub(super) fn with_function(key: u64, hash: u64) -> u64 {
    key.rotate_left(7) ^ hash.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

pub(super) fn with_call(key: u64, pc: u32, at: u32) -> u64 {
    key.rotate_left(7) ^ ((pc as u64) << 32 | at as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

fn place(function: u32) -> u32 {
    rdna::pcflow::FAR_BASE + function * rdna::pcflow::FAR_STEP
}

/// Magic, flags (1: wave64, 2: a proven switch), words of the program, functions, calls; each
/// function's words; the calls; the program; the functions.
fn write(main: &[u32], proven: bool, wave64: bool, functions: &[&[u32]], calls: &[(u32, u32)]) -> Vec<u32> {
    let mut w = MAGIC.to_vec();
    w.extend([wave64 as u32 | (proven as u32) << 1, main.len() as u32, functions.len() as u32, calls.len() as u32]);
    w.extend(functions.iter().map(|f| f.len() as u32));
    w.extend(calls.iter().flat_map(|&(pc, f)| [pc, f]));
    w.extend_from_slice(main);
    functions.iter().for_each(|f| w.extend_from_slice(f));
    w
}

/// The form in `words`; None: a plain program's words, or a form that is damaged.
pub(in crate::gpu) fn read(words: &[u32]) -> Option<Far<'_>> {
    let rest = words.strip_prefix(&MAGIC)?;
    let (head, rest) = rest.split_at_checked(4)?;
    let (flags, main, functions, calls) = (head[0], head[1] as usize, head[2] as usize, head[3] as usize);
    if flags > 3 || main == 0 || !(1..=64).contains(&functions) || calls > MOST_WORDS {
        return None;
    }
    let (lens, rest) = rest.split_at_checked(functions)?;
    let (pairs, rest) = rest.split_at_checked(2 * calls)?;
    let (main, mut rest) = rest.split_at_checked(main)?;
    let mut list = Vec::with_capacity(functions);
    for &n in lens {
        let (f, r) = rest.split_at_checked(n as usize)?;
        list.push(f);
        rest = r;
    }
    let calls: Vec<(u32, u32)> = pairs.chunks_exact(2).map(|p| (p[0], p[1])).collect();
    if !rest.is_empty() {
        return None;
    }
    let raw = super::hash_words(main);
    let mut key = if flags & 2 != 0 { super::proven_hash(raw) } else { raw };
    // (In the order `link_calls` meets them: a function at its first call.)
    let mut met = 0;
    for &(pc, f) in &calls {
        if f == met {
            key = with_function(key, super::hash_words(list.get(f as usize)?));
            met += 1;
        } else if f > met {
            return None;
        }
        key = with_call(key, pc, place(f));
    }
    (met as usize == functions).then_some(Far { main, proven: flags & 2 != 0, wave64: flags & 1 != 0, functions: list, calls, own: key ^ IN_PLACE })
}

/// Whether the program in `words` is the one that runs with this wave size: any plain one.
pub(in crate::gpu) fn fits(words: &[u32], wave64: bool) -> bool {
    read(words).is_none_or(|k| k.wave64 == wave64)
}

impl Far<'_> {
    /// The program as it runs, its calls replaced by the functions.
    pub fn program(&self) -> Result<Vec<rdna::Inst>, rdna::DecodeError> {
        let err = |why: &str| rdna::DecodeError(why.into());
        let mut main = rdna::decode_program(self.main)?;
        if self.proven {
            rdna::pcflow::mark_proven(&mut main);
        }
        let mut functions = Vec::with_capacity(self.functions.len());
        for (i, f) in self.functions.iter().enumerate() {
            let code = super::far_callee(f, super::hash_words(f)).ok_or_else(|| err("a function that cannot be linked from afar"))?;
            functions.push((place(i as u32) as i64, code));
        }
        let refs: Vec<(i64, &[rdna::Inst])> = functions.iter().map(|(at, c)| (*at, &c[..])).collect();
        let mut v = rdna::pcflow::link_decoded(&main, &refs)?;
        for &(pc, f) in &self.calls {
            rdna::pcflow::bind_call(&mut v, pc, place(f));
        }
        rdna::pcflow::inline_calls(&v, self.wave64).map_err(err)
    }
}

/// Word for word the same instructions at the same places. (By what they print: a comparison in
/// `rdna` itself would renew every stored translation.)
fn same_program(a: &[rdna::Inst], b: &[rdna::Inst]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| format!("{a:?}") == format!("{b:?}"))
}

/// `DS_FAR_KEPT=0`: none is kept (what an earlier session kept is used all the same).
fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("DS_FAR_KEPT").is_ok_and(|v| v.trim() == "0"))
}

/// The forms of this session, by the program's name.
static KEPT: Mutex<Option<HashMap<u64, Vec<u32>>>> = Mutex::new(None);

/// Whether `words` are such a form. The title never creates an object by its name: the jobs of
/// objects, which keep alive what a recent session used, pass it by, so the start's own job does
/// (until 2027-01-01 it made them for the store only, and each was late at its dispatch).
pub(in crate::gpu) fn alone(words: &[u32]) -> bool {
    read(words).is_some()
}

pub(in crate::gpu) fn kept(own: u64) -> Option<Vec<u32>> {
    KEPT.lock().as_ref()?.get(&own).cloned()
}

/// `link_calls` made `now`, named `own`, of the program at `addr` (named `code_hash`), the functions
/// `far` (address and place) and the calls `ties`. Kept only where the form gives exactly that.
pub(super) fn note(addr: u64, code_hash: u64, wave64: bool, far: &[(u64, u32)], ties: &[(u32, u32)], own: u64, now: &[rdna::Inst]) {
    if !on() || !crate::gpu::precompile::learning() || KEPT.lock().as_ref().is_some_and(|m| m.contains_key(&own)) {
        return;
    }
    let Ok((main, hash)) = super::program_code(addr) else { return };
    if hash != code_hash {
        return;
    }
    let Some(functions) = far.iter().map(|f| super::code_slice(f.0)).collect::<Option<Vec<_>>>() else { return };
    let calls: Vec<(u32, u32)> = ties.iter().map(|&(pc, at)| (pc, (at - rdna::pcflow::FAR_BASE) / rdna::pcflow::FAR_STEP)).collect();
    let words = write(&main, hash == super::proven_hash(super::hash_words(&main)), wave64, &functions, &calls);
    let same = words.len() <= MOST_WORDS && read(&words).is_some_and(|k| k.own == own && k.program().is_ok_and(|p| same_program(&p, now)));
    if !same {
        crate::info!("gpu: program {addr:#x} with {} far functions is not kept for the next start's preparation ({} words)", far.len(), words.len());
        return;
    }
    KEPT.lock().get_or_insert_with(HashMap::new).insert(own, words);
}
