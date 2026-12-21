//! Offline shader translation coverage (MAIN 19:51, ARCH): which instruction forms the given
//! guest programs use and whether the native re-encoder takes each.
//!
//! cargo run -p rdna --release --example isa_coverage -- [--native-owned] OUT.md PROGRAM.bin...
//!
//! A form is the mnemonic plus what changes its re-encoding: the encoding, SDWA/DPP, a MIMG
//! dimension. Each form is re-encoded alone (`[instruction, s_endpgm]`, `common_subset` with a code
//! base): "yes" when that passes; otherwise the refusal. Forms whose refusal is about descriptors
//! (buffer/image resources need a proved descriptor at run time) are "descriptor": the
//! instruction itself re-encodes once its descriptor is converted. Then each whole program is
//! re-encoded the same way and its first refusal counted. Never writes title code anywhere.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

const S_ENDPGM: u32 = 0xbf81_0000;

/// The engine's options (`reenc::prepare`): the title's float mode (every DeS program logged has
/// FLOAT_MODE 0xc0, f32 FTZ), wave64, and the entry VGPR allocation estimated from the highest
/// VGPR the code uses (the real one is PGM_RSRC1's, at least that).
fn opts(words: &[u32]) -> rdna::reenc::Opts {
    rdna::reenc::Opts {
        code_base: Some(0x1_0000_0000),
        float_mode: Some(0xc0),
        // (Programs with M0-relative moves: the listing refuses them, so the full 256; the engine has
        // PGM_RSRC1's. The M0 index proofs still apply.)
        guest_vgprs: Some(rdna::reenc::first_free_vgpr(words).map_or(256, |v| v.next_multiple_of(4).clamp(4, 256))),
        guest_wave: Some(64),
        ..Default::default()
    }
}

fn form(i: &rdna::Inst) -> String {
    let mut s = format!("{:?} {}", i.enc, i.name().unwrap_or("UNKNOWN"));
    match i.ext {
        rdna::Ext::Sdwa(_) => s.push_str(" sdwa"),
        rdna::Ext::Dpp16(_) => s.push_str(" dpp16"),
        rdna::Ext::Dpp8(..) => s.push_str(" dpp8"),
        rdna::Ext::None => {}
    }
    if i.enc == rdna::Enc::Mimg {
        const DIM: [&str; 8] = ["1d", "2d", "3d", "cube", "1d_array", "2d_array", "2d_msaa", "2d_msaa_array"];
        let _ = write!(s, " dim:{}", DIM.get(i.mimg_dim() as usize).unwrap_or(&"?"));
    }
    s
}

/// The refusal without the PC and numbers: the class to count.
fn class(r: &str) -> String {
    let r = r.split_once(": ").filter(|(pc, _)| pc.starts_with("0x")).map_or(r, |(_, rest)| rest);
    r.split_whitespace().map(|w| if w.chars().any(|c| c.is_ascii_digit()) && !w.contains('_') { "N" } else { w }).collect::<Vec<_>>().join(" ")
}

fn descriptor_class(r: &str) -> bool {
    ["descriptor", "V#", "T#", "S#", "provenance", "resource"].iter().any(|k| r.contains(k))
}

fn main() {
    let mut args: Vec<String> = std::env::args().skip(1).collect();
    // `--native-owned`: as the standalone native backend runs (guest T#s pass through).
    let native_owned = args.first().is_some_and(|a| a == "--native-owned");
    if native_owned {
        args.remove(0);
        rdna::reenc::set_native_owned(true);
    }
    assert!(args.len() >= 2, "[--native-owned] OUT.md PROGRAM.bin...");
    // form -> (occurrences, programs)
    let mut forms: BTreeMap<String, (u64, BTreeSet<usize>, Vec<u32>)> = BTreeMap::new();
    let mut whole: BTreeMap<String, (u64, String)> = BTreeMap::new();
    let (mut programs, mut undecodable, mut passed) = (0usize, 0usize, 0usize);
    for (n, path) in args[1..].iter().enumerate() {
        let bytes = std::fs::read(path).unwrap();
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let Ok(code) = rdna::decode_program(&words) else {
            undecodable += 1;
            continue;
        };
        programs += 1;
        for i in &code {
            let at = i.pc as usize / 4;
            let e = forms.entry(form(i)).or_insert_with(|| (0, BTreeSet::new(), words[at..at + i.len as usize].to_vec()));
            e.0 += 1;
            e.1.insert(n);
        }
        match rdna::reenc::common_subset_with(&words, &opts(&words)) {
            Ok(_) => passed += 1,
            Err(e) => {
                let pc = e.0.split_once(':').and_then(|(p, _)| u32::from_str_radix(p.trim_start_matches("0x"), 16).ok());
                let at = pc.and_then(|pc| code.iter().find(|i| i.pc == pc)).map(form).unwrap_or_default();
                let w = whole.entry(class(&e.0)).or_insert((0, at));
                w.0 += 1;
            }
        }
    }
    // Each form alone.
    let mut rows = Vec::new();
    for (f, (occ, progs, i)) in &forms {
        let mut w = i.clone();
        w.push(S_ENDPGM);
        let form_gate = rdna::decode_program(&w).ok().and_then(|c| rdna::reenc::resource_form_refusal(&c[0]));
        let verdict = match rdna::reenc::common_subset_with(&w, &opts(&w)) {
            Ok(_) if form_gate.is_some() => format!("**no**: {}", class(&form_gate.unwrap())),
            Ok(_) => "yes".to_string(),
            Err(e) if descriptor_class(&e.0) => format!("descriptor ({})", class(&e.0)),
            Err(e) => format!("**no**: {}", class(&e.0)),
        };
        rows.push((progs.len(), *occ, f.clone(), verdict));
    }
    rows.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)).then(a.2.cmp(&b.2)));
    let no: Vec<_> = rows.iter().filter(|r| r.3.starts_with("**no**")).collect();
    let desc = rows.iter().filter(|r| r.3.starts_with("descriptor")).count();
    let mut blocked = BTreeSet::new();
    for r in &no {
        blocked.extend(forms[&r.2].1.iter().copied());
    }
    let image_blocked: BTreeSet<usize> = no.iter().filter(|r| r.2.starts_with("Mimg")).flat_map(|r| forms[&r.2].1.iter().copied()).collect();
    let mut out = String::new();
    let _ = writeln!(out, "# Shader translation coverage{}\n", if native_owned { " (standalone native: guest T#s pass through)" } else { "" });
    let _ = writeln!(out, "{programs} programs ({undecodable} undecodable), {} instruction forms: **{} yes**, **{} no**, {desc} need a converted descriptor.\n",
        rows.len(), rows.len() - no.len() - desc, no.len());
    let _ = writeln!(out, "**{} of {programs} programs use a refused form** ({} of them an image form). The bridge's own lifting (ACO) is not checked here: it needs the bridge.\n",
        blocked.len(), image_blocked.len());
    let _ = writeln!(out, "Whole programs re-encoded (the engine's options, no descriptor conversion): {passed} of {programs} pass.\n");
    let _ = writeln!(out, "## Forms the re-encoder refuses (fix list), by programs using them\n\n| programs | uses | form | refusal |\n|---:|---:|---|---|");
    for r in &no {
        let _ = writeln!(out, "| {} | {} | `{}` | {} |", r.0, r.1, r.2, r.3.trim_start_matches("**no**: "));
    }
    let _ = writeln!(out, "\n## Whole-program first refusals\n\n| programs | refusal | first at (form) |\n|---:|---|---|");
    let mut w: Vec<_> = whole.iter().collect();
    w.sort_by(|a, b| b.1.0.cmp(&a.1.0));
    for (c, (n, at)) in w {
        let _ = writeln!(out, "| {n} | {c} | `{at}` |");
    }
    let _ = writeln!(out, "\n## Every form\n\n| programs | uses | form | native |\n|---:|---:|---|---|");
    for r in &rows {
        let _ = writeln!(out, "| {} | {} | `{}` | {} |", r.0, r.1, r.2, r.3);
    }
    std::fs::write(&args[0], out).unwrap();
    println!("{programs} programs, {} forms, {} no, {desc} descriptor, whole pass {passed}", rows.len(), no.len());
}
