//! Rules of SPIR-V a translation must keep that its builder does not check, for tests: every
//! translation a test makes goes through `check`, where `spirv-val` need not be installed.

/// The instructions of a module: (opcode, all its words).
pub fn ops(module: &[u32]) -> impl Iterator<Item = (u32, &[u32])> {
    let mut rest = module.get(5..).unwrap_or(&[]);
    std::iter::from_fn(move || {
        let n = (*rest.first()? >> 16).max(1) as usize;
        let (ins, after) = rest.split_at(n.min(rest.len()));
        rest = after;
        Some((ins[0] & 0xFFFF, ins))
    })
}

/// Variables of a function come first in its first block, and the phis of a block first in it. The
/// float minimum and maximum take operands of their own type. A fragment stage has no position.
/// The size of an image has its dimensions, and an array is accessed by its elements' type.
pub fn check(module: &[u32]) -> Result<(), String> {
    const FUNCTION: u32 = 54;
    const VARIABLE: u32 = 59;
    const PHI: u32 = 245;
    const LABEL: u32 = 248;
    // (OpLine, OpNoLine.)
    const LINES: [u32; 2] = [8, 317];
    const EXT_INST: u32 = 12;
    // (GLSL.std.450's FMin, FMax, NMin and NMax.)
    const FLOAT_MIN_MAX: [u32; 4] = [37, 40, 79, 80];
    // (OpEntryPoint, OpDecorate; execution model Fragment, decoration BuiltIn, built-in Position.)
    let fragment = ops(module).any(|(op, w)| op == 15 && w.get(1) == Some(&4));
    if fragment && ops(module).any(|(op, w)| op == 71 && w.get(2..4) == Some(&[11, 0][..])) {
        return Err("SPIR-V: a fragment stage with a position".into());
    }
    // The types of the constants, the loads and the results of conversions and arithmetic.
    let mut types = std::collections::HashMap::new();
    // The declared types by id: their words.
    let decl: std::collections::HashMap<u32, &[u32]> = ops(module).filter(|(op, w)| (19..=32).contains(op) && w.len() > 1).map(|(_, w)| (w[1], w)).collect();
    let is = |t: u32, op: u32| decl.get(&t).copied().filter(|w| w[0] & 0xFFFF == op);
    // (OpTypePointer, OpTypeStruct of one member, OpTypeRuntimeArray: the element behind a pointer.)
    let behind = |p: u32| is(p, 32).map(|w| w[3]);
    let element = |p: u32| is(is(behind(p)?, 30).filter(|w| w.len() == 3)?[2], 29).map(|w| w[2]);
    // (OpTypeImage: Dim 3D is 2; arrayed.)
    let size_of = |t: u32| is(t, 25).map(|w| 2 + (w[3] == 2) as u32 + w[5]);
    let mut variables = std::collections::HashMap::new();
    // Blocks begun in the function, and whether something else came before in the block.
    let (mut blocks, mut vars_over, mut phis_over) = (0, false, false);
    for (op, w) in ops(module) {
        if op == EXT_INST && w.len() == 7 && FLOAT_MIN_MAX.contains(&w[4]) {
            if let Some(a) = w[5..].iter().find(|a| types.get(*a).is_some_and(|t| *t != w[1])) {
                return Err(format!("SPIR-V: %{} takes %{a}, which is of another type", w[2]));
            }
        }
        if op == VARIABLE {
            variables.insert(w[2], w[1]);
        }
        // (OpAccessChain of the block's member 0 and an index.)
        if op == 65 && w.len() == 6 {
            if let Some(el) = variables.get(&w[3]).and_then(|&p| element(p)).filter(|&el| behind(w[1]) != Some(el)) {
                return Err(format!("SPIR-V: %{} reads an array of %{el} as another type", w[2]));
            }
        }
        // (OpImageQuerySizeLod.)
        if op == 103 {
            let (n, got) = (types.get(&w[3]).and_then(|&t| size_of(t)), is(w[1], 23).map(|v| v[3]));
            if n.is_some() && got.is_some() && n != got {
                return Err(format!("SPIR-V: %{} asks an image of {n:?} dimensions for {got:?}", w[2]));
            }
        }
        if matches!(op, EXT_INST | 43 | 61 | 109..=148) && w.len() > 2 {
            types.insert(w[2], w[1]);
        }
        match op {
            FUNCTION => (blocks, vars_over, phis_over) = (0, false, false),
            LABEL => {
                blocks += 1;
                phis_over = false;
                // (Its parameters come before the first label.)
                vars_over &= blocks > 1;
            }
            VARIABLE if blocks > 1 || blocks == 1 && vars_over => return Err(format!("SPIR-V: variable %{} is declared inside its function", w[2])),
            PHI if phis_over => return Err(format!("SPIR-V: phi %{} is not first in its block", w[2])),
            _ if LINES.contains(&op) => {}
            _ => {
                vars_over |= op != VARIABLE;
                phis_over |= op != PHI;
            }
        }
    }
    Ok(())
}

#[test]
fn a_float_minimum_of_an_integer_is_found() {
    // (Type 1: float, 2: integer; %10 float, %11 integer; import 3; 79: NMin.)
    let m = |b: u32| {
        let mut v = vec![0x0723_0203, 0x1_0000, 0, 100, 0];
        for i in [&[43, 1, 10, 0][..], &[43, 2, 11, 0], &[12, 1, 12, 3, 79, 10, b]] {
            v.push((i.len() as u32) << 16 | i[0]);
            v.extend(&i[1..]);
        }
        v
    };
    assert_eq!(check(&m(10)), Ok(()));
    assert!(check(&m(11)).is_err());
}

#[test]
fn late_variables_and_phis_are_found() {
    let m = |body: &[&[u32]]| {
        let mut v = vec![0x0723_0203, 0x1_0000, 0, 100, 0];
        for i in body {
            v.push((i.len() as u32) << 16 | i[0]);
            v.extend(&i[1..]);
        }
        v
    };
    let (f, l, var, add, phi) = ([54, 1, 2, 0, 3], [248, 4], [59, 5, 6, 7], [128, 1, 8, 9, 9], [245, 1, 10, 9, 4]);
    assert_eq!(check(&m(&[&f, &l, &var, &var, &add])), Ok(()));
    assert_eq!(check(&m(&[&f, &[55, 1, 11], &l, &var, &add])), Ok(()));
    assert!(check(&m(&[&f, &l, &add, &var])).is_err());
    assert!(check(&m(&[&f, &l, &var, &l, &var])).is_err());
    assert_eq!(check(&m(&[&f, &l, &add, &l, &phi, &add])), Ok(()));
    assert!(check(&m(&[&f, &l, &add, &phi])).is_err());
}
