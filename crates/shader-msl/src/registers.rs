//! Lower the emitter's register references to scalar MSL locals.
use std::collections::BTreeSet;
use std::fmt::Write;

const DECL: &str = "uint s[128]={0}, v[256]={0};";
pub(super) const PROGRAM: &str = "/* rdna program */";

pub(super) fn lower(source: &mut String, start: usize) {
    let body = &source[start..];
    let (prefix, body) = body.split_once(DECL).expect("register declaration");
    let mut used = [BTreeSet::new(), BTreeSet::new()];
    let dynamic_s = body.contains("s[min(") || body.contains("s[dst]");
    let dynamic_v = body.contains("v[(");
    let dynamic_write = body.match_indices("v[(").any(|(pos, _)| {
        body[pos..]
            .split_once(")&255u]")
            .is_some_and(|(_, tail)| tail.starts_with('='))
    });
    let v_count = if dynamic_write {
        256
    } else {
        body.match_indices("v[")
            .filter_map(|(pos, _)| {
                body[pos + 2..]
                    .split_once(']')
                    .and_then(|(n, _)| n.parse::<u16>().ok())
            })
            .max()
            .unwrap_or(0)
            + 1
    };
    let mut bounded = body.to_owned();
    if dynamic_v && !dynamic_write && v_count < 256 {
        let mut result = String::new();
        let mut rest = body;
        while let Some((before, index)) = rest.split_once("v[(") {
            let Some((index, tail)) = index.split_once(")&255u]") else {
                break;
            };
            result.push_str(before);
            write!(result, "((({index})&255u)<{v_count}u?v[({index})&255u]:0u)").unwrap();
            rest = tail;
        }
        result.push_str(rest);
        bounded = result;
    }
    let body = &bounded;
    // Launch state assignments are emitted before the instruction bodies. Remove
    // unused input initialization as well as the corresponding scalar local.
    let (init, program) = body.split_once(PROGRAM).expect("program marker");
    let mut needed = [BTreeSet::new(), BTreeSet::new()];
    for (bank, pattern) in ["s[", "v["].into_iter().enumerate() {
        for (pos, _) in program.match_indices(pattern) {
            if let Some((index, _)) = program[pos + 2..].split_once(']') {
                if let Ok(reg) = index.parse::<u16>() {
                    needed[bank].insert(reg);
                } else if let Some((base, _)) = index.split_once('+') {
                    if let Ok(reg) = base.parse::<u16>() {
                        needed[bank].extend([reg, reg + 1]);
                    }
                }
            }
        }
    }
    let mut output = String::with_capacity(body.len());
    let mut rest = body.as_str();
    let mut previous = None;
    while let Some(pos) = rest.find(['s', 'v']) {
        let (before, tail) = rest.split_at(pos);
        output.push_str(before);
        let kind = tail.as_bytes()[0];
        let boundary = !before
            .as_bytes()
            .last()
            .copied()
            .or(previous)
            .is_some_and(|b| b.is_ascii_alphanumeric() || b == b'_');
        if boundary
            && tail.as_bytes().get(1) == Some(&b'[')
            && !(kind == b'v' && dynamic_v)
            && !(kind == b's' && dynamic_s)
        {
            if let Some(end) = tail.find(']') {
                let index = &tail[2..end];
                let bank = usize::from(kind == b'v');
                if let Ok(reg) = index.parse::<u16>() {
                    let in_init = body.len() - rest.len() + pos < init.len();
                    if in_init && !needed[bank].contains(&reg) && tail[end + 1..].starts_with('=') {
                        if let Some((_, after)) = tail[end + 1..].split_once(';') {
                            output.push(';');
                            rest = after;
                            previous = Some(b';');
                            continue;
                        }
                    }
                    used[bank].insert(reg);
                    write!(output, "{}{reg}", kind as char).unwrap();
                    rest = &tail[end + 1..];
                    previous = Some(b']');
                    continue;
                }
                if kind == b's' {
                    if let Some((base, lane)) = index.split_once('+') {
                        if let Ok(reg) = base.parse::<u16>() {
                            used[0].extend([reg, reg + 1]);
                            write!(output, "(({lane})?s{}:s{reg})", reg + 1).unwrap();
                            rest = &tail[end + 1..];
                            previous = Some(b']');
                            continue;
                        }
                    }
                }
            }
        }
        output.push(kind as char);
        rest = &tail[1..];
        previous = Some(kind);
    }
    output.push_str(rest);
    let mut result = prefix.to_owned();
    for (bank, regs) in used.iter().enumerate() {
        let kind = if bank == 0 { 's' } else { 'v' };
        for reg in regs {
            write!(result, "uint {kind}{reg}=0u; ").unwrap();
        }
    }
    if dynamic_s {
        result.push_str("uint s[128]={0};");
    }
    if dynamic_v {
        write!(result, "uint v[{v_count}]={{0}};").unwrap();
    }
    result.push_str(&output);
    source.truncate(start);
    source.push_str(&result);
}
