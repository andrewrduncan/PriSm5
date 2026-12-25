//! Census of subroutine calls in stored programs: `calls <users> <name>=<store.code>...` reads the
//! learned programs' code files (`<store>.code`: code hash, word count, words), each program once
//! per name, and sorts every `s_swappc_b64` by how its target is made: one `link_calls` links
//! (from user data or a constant), or `s_getpc_b64` plus a constant and an offset read from a table
//! behind the code (past its last instruction), in the code, `s_getpc_b64` plus a constant alone,
//! or another kind of value. `users`: the user SGPRs assumed for every program (the stores do not
//! keep them with the code).

use rdna::analysis::{self, Prov};
use rdna::{Enc, Inst};
use std::collections::{BTreeMap, HashSet};

/// How the target pair of the call at index `k` is made, walking back over the instructions that
/// write the pair (branches passed over: a census, not a proof).
fn form(code: &[Inst], k: usize, end: u32) -> String {
    let pair = code[k].ssrc0();
    let (mut delta, mut loaded) = (0i64, false);
    for j in (k.saturating_sub(1024)..k).rev() {
        let i = &code[j];
        let name = i.name().unwrap_or("");
        let d = i.sdst();
        if name == "s_getpc_b64" && d == pair {
            let base = (i.pc as i64 + 4 * i.len as i64 + delta) as u32;
            return match (loaded, base >= end) {
                (true, true) => "getpc + table behind the code".into(),
                (true, false) => "getpc + table in the code".into(),
                (false, _) => "getpc + constant".into(),
            };
        }
        let writes_pair = match i.enc {
            Enc::Sop1 | Enc::Sop2 | Enc::Sopk => d == pair || d == pair + 1 || (name.ends_with("_b64") && d + 1 == pair),
            Enc::Smem => {
                let n = name.rsplit("dwordx").next().and_then(|s| s.parse::<u16>().ok()).filter(|_| name.contains("dwordx")).unwrap_or(1);
                (d..d + n).contains(&pair) || (d..d + n).contains(&(pair + 1))
            }
            _ => false,
        };
        if !writes_pair {
            continue;
        }
        // (Either operand order for an add: `s_add_u32 s12, 0x3ab8, s12`.)
        let other = if i.ssrc0() == pair { Some(i.ssrc1()) } else if name == "s_add_u32" && i.ssrc1() == pair { Some(i.ssrc0()) } else { None };
        if i.enc == Enc::Sop2 && d == pair && matches!(name, "s_add_u32" | "s_sub_u32") && other.is_some() {
            match i.lit.filter(|_| other == Some(rdna::OP_LITERAL)) {
                Some(c) => delta += if name == "s_add_u32" { c as i32 as i64 } else { -(c as i32 as i64) },
                None => loaded = true,
            }
            continue;
        }
        if i.enc == Enc::Sop2 && d == pair + 1 && (i.ssrc0() == pair + 1 || i.ssrc1() == pair + 1) && matches!(name, "s_addc_u32" | "s_subb_u32") {
            continue;
        }
        return format!("other ({name})");
    }
    "other (no writer seen)".into()
}

fn kind(p: &Prov) -> &'static str {
    match p {
        Prov::Unknown => "unknown",
        Prov::User(_) => "user",
        Prov::Const(_) => "const",
        Prov::Mem(..) => "memory",
        Prov::PtrLo(..) | Prov::PtrHi(..) => "pointer",
        Prov::Table(..) => "table",
        Prov::Expr(_) => "expression",
        Prov::Record(_) => "record",
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let users: u16 = a[1].parse().expect("user SGPRs");
    // name → (programs, with calls, calls, by form, unlinked programs)
    let mut games: BTreeMap<String, (usize, usize, usize, BTreeMap<String, usize>, Vec<u64>)> = BTreeMap::new();
    let mut seen: HashSet<(String, u64)> = HashSet::new();
    for arg in &a[2..] {
        let (name, path) = arg.split_once('=').expect("name=path");
        let Ok(b) = std::fs::read(path) else { continue };
        let g = games.entry(name.to_string()).or_default();
        let mut at = 0usize;
        while at + 12 <= b.len() {
            let h = u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
            let n = u32::from_le_bytes(b[at + 8..at + 12].try_into().unwrap()) as usize;
            let next = at + 12 + 4 * n;
            if h == 0 || n == 0 || n > 1 << 18 || next > b.len() {
                at += 4;
                continue;
            }
            let words: Vec<u32> = b[at + 12..next].chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            at = next;
            if !seen.insert((name.to_string(), h)) {
                continue;
            }
            g.0 += 1;
            let Ok(code) = rdna::decode_program(&words) else { continue };
            if !code.iter().any(|i| i.name() == Some("s_swappc_b64")) {
                continue;
            }
            g.1 += 1;
            let end = code.last().map_or(0, |i| i.pc + 4 * i.len as u32);
            let plan = analysis::analyze(&code, users, 0);
            let mut unlinked = false;
            for (pc, lo, hi) in &plan.calls {
                g.2 += 1;
                let f = if matches!(lo, Prov::User(_) | Prov::Const(_)) && matches!(hi, Prov::User(_) | Prov::Const(_)) {
                    "linked (user data or constant)".to_string()
                } else {
                    unlinked = true;
                    let k = code.iter().position(|i| i.pc == *pc).expect("the call");
                    format!("{} [{}]", form(&code, k, end), kind(lo))
                };
                *g.3.entry(f).or_default() += 1;
            }
            if unlinked {
                g.4.push(h);
            }
        }
    }
    for (name, (n, with, calls, forms, unlinked)) in &games {
        println!("{name}: {n} programs, {with} with calls ({calls} calls), {} with a call not linked", unlinked.len());
        for (f, c) in forms {
            println!("    {c:6} {f}");
        }
        if !unlinked.is_empty() {
            println!("    e.g. {}", unlinked.iter().take(4).map(|h| format!("{h:016x}")).collect::<Vec<_>>().join(" "));
        }
    }
}
