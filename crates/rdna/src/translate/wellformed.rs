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

/// Variables of a function come first in its first block, and the phis of a block first in it.
pub fn check(module: &[u32]) -> Result<(), String> {
    const FUNCTION: u32 = 54;
    const VARIABLE: u32 = 59;
    const PHI: u32 = 245;
    const LABEL: u32 = 248;
    // (OpLine, OpNoLine.)
    const LINES: [u32; 2] = [8, 317];
    // Blocks begun in the function, and whether something else came before in the block.
    let (mut blocks, mut vars_over, mut phis_over) = (0, false, false);
    for (op, w) in ops(module) {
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
