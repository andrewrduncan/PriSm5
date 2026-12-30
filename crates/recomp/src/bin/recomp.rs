//! `recomp inventory <game archive or folder or module file> [module path in the game]`: what
//! a module's code holds, for planning its translation (default module: `eboot.bin`).

use std::path::Path;

fn read_module(src: &Path, member: &str) -> Result<Vec<u8>, String> {
    if src.is_file() && dsconfig::zar::is_archive_path(src) {
        let a = dsconfig::zar::Archive::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        let n = a.lookup(member).ok_or_else(|| format!("{member}: not in {}", src.display()))?;
        a.read_all(n).map_err(|e| e.to_string())
    } else if src.is_dir() {
        std::fs::read(src.join(member)).map_err(|e| e.to_string())
    } else {
        std::fs::read(src).map_err(|e| e.to_string())
    }
}

/// The game's modules: `eboot.bin` and the libraries in `sce_module`.
fn game_modules(src: &Path) -> Result<Vec<String>, String> {
    let mut out = vec!["eboot.bin".to_string()];
    let libs: Vec<String> = if src.is_file() && dsconfig::zar::is_archive_path(src) {
        let a = dsconfig::zar::Archive::open(src).map_err(|e| format!("{}: {e}", src.display()))?;
        match a.lookup("sce_module") {
            Some(n) => a.files_under(n).into_iter().map(|f| if f.starts_with("sce_module/") { f } else { format!("sce_module/{f}") }).collect(),
            None => vec![],
        }
    } else {
        std::fs::read_dir(src.join("sce_module")).map(|d| d.flatten().map(|e| format!("sce_module/{}", e.file_name().to_string_lossy())).collect()).unwrap_or_default()
    };
    out.extend(libs.into_iter().filter(|f| dsconfig::game::is_library(f.rsplit('/').next().unwrap_or(f))));
    out.sort();
    Ok(out)
}

/// Translates every instruction of the game's modules but the branches, calls and returns
/// (step 3's), and reports what does not translate.
fn coverage(src: &Path) -> Result<(), String> {
    use iced_x86::FlowControl;
    let mut fails: std::collections::BTreeMap<String, (usize, String)> = Default::default();
    let mut total = 0usize;
    for m in game_modules(src)? {
        let img = recomp::image::Image::from_file(read_module(src, &m)?).map_err(|e| format!("{m}: {e}"))?;
        for i in img.instructions().map_err(|e| format!("{m}: {e}"))? {
            if i.flow_control() != FlowControl::Next {
                continue;
            }
            total += 1;
            let mut a = recomp::a64::Asm::new();
            if let Err(e) = recomp::lift::Lifter::new(&mut a, recomp::state::flag::ARITH).lift(&i) {
                let f = fails.entry(format!("{:?}", i.code())).or_insert((0, format!("{i}: {}", e.0)));
                f.0 += 1;
            }
        }
    }
    let n: usize = fails.values().map(|f| f.0).sum();
    println!("{total} instructions (not control flow), {n} not translated");
    for (c, (k, ex)) in &fails {
        println!("  {k:>7} {c}: {ex}");
    }
    Ok(())
}

/// `recomp translate <game> [--module M|all]`: whole modules translated; what came out.
fn translate(a: &[String]) -> Result<(), String> {
    let src = Path::new(&a[0]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|p| a.get(p + 1)).cloned();
    let member = opt("--module").unwrap_or_else(|| "all".into());
    let members = if member == "all" { game_modules(src)? } else { member.split(',').map(String::from).collect() };
    let title = match opt("--title") {
        Some(id) => Some(recomp::patches::for_title(&id).ok_or_else(|| format!("{id}: no patches for that title"))?),
        None => None,
    };
    for m in &members {
        let img = recomp::image::Image::from_file(read_module(src, m)?).map_err(|e| format!("{m}: {e}"))?;
        let t = std::time::Instant::now();
        let applied = match &title {
            Some(title) => {
                let (a, report) = recomp::patches::Applied::for_module(title, module_file(m), &img);
                report.iter().for_each(|l| println!("  {l}"));
                a
            }
            None => Default::default(),
        };
        let tr = recomp::translate::translate_patched(&img, &applied).map_err(|e| format!("{m}: {e}"))?;
        let s = &tr.stats;
        println!(
            "{m}: {} functions (+{} regions outside them), {} instructions -> {:.1} MiB of arm64 ({:.2} words each) in {:.2?}",
            s.functions,
            s.extra_regions,
            s.instructions,
            tr.code.len() as f64 * 4.0 / 1048576.0,
            tr.code.len() as f64 / s.instructions.max(1) as f64,
            t.elapsed()
        );
        println!(
            "  entry points {}, jump tables {}, jumps through pointers {}, other indirect jumps {}, branch targets not translated {}, instructions not translated {}",
            tr.entries.len(),
            s.jump_tables,
            s.got_jumps,
            s.jump_tables_unresolved,
            s.targets_unbound,
            s.untranslated_count()
        );
        if title.is_some() {
            println!("  patches: {} calls placed, {} instructions relaxed", s.patch_calls, s.relaxed);
        }
        for (c, (k, ex)) in &s.untranslated {
            println!("  {k:>7} {c}: {ex}");
        }
    }
    Ok(())
}

/// A module's file name, as title patches name it (`module eboot.bin`).
fn module_file(m: &str) -> &str {
    m.rsplit('/').next().unwrap_or(m)
}

/// `recomp patches <game> [title ID]`: every title file read, and the patches of this game's
/// title (by ID, or the file whose `ids` its `param.json` has) checked against its modules.
fn patches(a: &[String]) -> Result<(), String> {
    let src = Path::new(&a[0]);
    let mut found = None;
    for t in recomp::patches::titles() {
        let t = t?;
        println!("{}: {} ({}), {} patches", t.file, t.name, t.ids.join(" "), t.patches.len());
        if a.get(1).is_some_and(|id| t.ids.contains(id)) {
            found = Some(t);
        }
    }
    let Some(t) = found else {
        return match a.get(1) {
            Some(id) => Err(format!("{id}: no title file has it")),
            None => Ok(()),
        };
    };
    let mut bad = 0;
    let modules = game_modules(src)?;
    // (A module the patches name that the game doesn't have: none of its patches checked.)
    let mut named: Vec<&str> = t.patches.iter().map(|p| p.module.as_str()).collect();
    named.sort_unstable();
    named.dedup();
    for n in named {
        if !modules.iter().any(|m| module_file(m) == n) {
            let k = t.patches.iter().filter(|p| p.module == n).count();
            bad += k;
            println!("  {n}: not in the game: its {k} patches not checked");
        }
    }
    for m in modules {
        if !t.patches.iter().any(|p| p.module == module_file(&m)) {
            continue;
        }
        let img = recomp::image::Image::from_file(read_module(src, &m)?).map_err(|e| format!("{m}: {e}"))?;
        let (_, report) = recomp::patches::Applied::for_module(&t, module_file(&m), &img);
        for l in report {
            bad += l.ends_with("not applied") as usize;
            println!("  {l}");
        }
    }
    if bad > 0 { Err(format!("{bad} patches not applied")) } else { Ok(()) }
}

/// `recomp expect <game> <module> <hex address> [length]`: the `expect` line of a patch there
/// (default length: the instruction's).
fn expect(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let at = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let n = match a.get(3) {
        Some(v) => v.parse::<u64>().map_err(|e| e.to_string())?,
        None => {
            let b = img.bytes.get(at as usize..).ok_or("past the image")?;
            let mut d = iced_x86::Decoder::with_ip(64, b, at, iced_x86::DecoderOptions::NONE);
            d.decode().len() as u64
        }
    };
    let b = img.bytes.get(at as usize..(at + n) as usize).ok_or("past the image")?;
    println!("expect {n} {:#018x}", recomp::patches::fnv1a(b));
    Ok(())
}

/// `recomp dis <game> <module> <address> [count] [back]`: the module's code there, decoded
/// (from `back` bytes before the address).
fn dis(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let at = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(16);
    let back: u64 = a.get(4).and_then(|v| v.parse().ok()).unwrap_or(0);
    let s = at - back;
    let f = img.functions()?.into_iter().find(|f| f.0 <= at && at < f.1);
    println!("(function: {f:x?})");
    let mut d = iced_x86::Decoder::with_ip(64, &img.bytes[s as usize..], s, iced_x86::DecoderOptions::NONE);
    for _ in 0..n {
        let i = d.decode();
        let bytes: String = img.bytes[i.ip() as usize..i.next_ip() as usize].iter().map(|b| format!("{b:02x}")).collect();
        println!("{}{:#x}  {bytes:<24} {i}", if i.ip() == at { ">" } else { " " }, i.ip());
    }
    Ok(())
}

/// `imm <game> <module> <mask> <value>`: the instructions of the module's functions with an
/// immediate `i` where `i & mask == value`, and their functions.
fn imm(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let hex = |v: &str| u64::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|e| e.to_string());
    let (mask, want) = (hex(&a[2])?, hex(&a[3])?);
    for f in img.functions()? {
        let mut d = iced_x86::Decoder::with_ip(64, &img.bytes[f.0 as usize..f.1 as usize], f.0, iced_x86::DecoderOptions::NONE);
        while d.can_decode() {
            let i = d.decode();
            let hit = (0..i.op_count()).any(|k| {
                use iced_x86::OpKind::*;
                matches!(i.op_kind(k), Immediate8 | Immediate16 | Immediate32 | Immediate64 | Immediate8to16 | Immediate8to32 | Immediate8to64 | Immediate32to64)
                    && i.immediate(k) & mask == want
            });
            if hit {
                println!("{:#x} (function {:#x})  {i}", i.ip(), f.0);
            }
        }
    }
    Ok(())
}

/// `bytes <game> <module> <hex bytes>|"text"`: where the module's image holds them, code no
/// function list covers too.
fn bytes(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let want: Vec<u8> = match a[2].strip_prefix('"').and_then(|t| t.strip_suffix('"')) {
        Some(t) => t.bytes().collect(),
        None => (0..a[2].len() / 2).map(|k| u8::from_str_radix(&a[2][2 * k..2 * k + 2], 16).map_err(|e| e.to_string())).collect::<Result<_, _>>()?,
    };
    if want.is_empty() {
        return Err("no bytes to look for".into());
    }
    for (at, w) in img.bytes.windows(want.len()).enumerate() {
        if w == want {
            println!("{at:#x}{}", if (at as u64) < img.code.1 { " (code)" } else { "" });
        }
    }
    Ok(())
}

/// `refs <game> <module> <address>...`: the instructions of the module's functions with a memory
/// operand at one of the addresses (relative to the instruction), and their functions.
fn refs(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let at: Vec<u64> = a[2..].iter().map(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|e| e.to_string())).collect::<Result<_, _>>()?;
    for f in img.functions()? {
        let mut d = iced_x86::Decoder::with_ip(64, &img.bytes[f.0 as usize..f.1 as usize], f.0, iced_x86::DecoderOptions::NONE);
        while d.can_decode() {
            let i = d.decode();
            if i.is_ip_rel_memory_operand() && at.contains(&i.ip_rel_memory_address()) {
                println!("{:#x} reads {:#x} (function {:#x}..{:#x})  {i}", i.ip(), i.ip_rel_memory_address(), f.0, f.1);
            }
        }
    }
    Ok(())
}

/// `guestpc <game> <module> <hex offset>...`: the guest address each offset of the module's
/// translated code (from the image base, as loaded: a host pc minus the base) comes from.
fn guestpc(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let tr = recomp::translate::translate(&img)?;
    let fns = img.functions()?;
    for v in &a[2..] {
        let o = u64::from_str_radix(v.trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
        match o.checked_sub(tr.blob_offset).map(|c| tr.guest_of((c / 4) as u32)) {
            Some(Some(g)) => {
                let f = fns.iter().find(|f| f.0 <= g && g < f.1).map_or(String::from("-"), |f| format!("{:#x}", f.0));
                println!("{o:#x}: guest {g:#x} function {f} (code +{:#x})", o - tr.blob_offset)
            }
            _ => println!("{o:#x}: not in the translated code"),
        }
    }
    Ok(())
}

/// `symbols <game> <module>`: the module's defined symbols (name, address, the function's end).
fn symbols(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let fns = img.functions()?;
    for (n, v) in &img.symbols {
        let end = fns.iter().find(|f| f.0 == *v).map_or(0, |f| f.1);
        println!("{n} {v:#x} {end:#x}");
    }
    Ok(())
}

/// `hostdis <game> <module> <hexaddr> [count]`: the translation of `count` guest instructions
/// from the address, each followed by its arm64 (through clang and llvm-objdump).
fn hostdis(a: &[String]) -> Result<(), String> {
    let img = recomp::image::Image::from_file(read_module(Path::new(&a[0]), &a[1])?)?;
    let at = u64::from_str_radix(a[2].trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let n: usize = a.get(3).and_then(|v| v.parse().ok()).unwrap_or(16);
    let tr = recomp::translate::translate(&img)?;
    let mut d = iced_x86::Decoder::with_ip(64, &img.bytes[at as usize..], at, iced_x86::DecoderOptions::NONE);
    let ips: Vec<iced_x86::Instruction> = (0..n).map(|_| d.decode()).collect();
    let end = ips.last().map_or(at, |i| i.next_ip());
    // Words of the instructions in [at, end), in blob order.
    let mut asm = String::from(".text\n");
    let mut marks = Vec::new();
    for (k, e) in tr.pcmap.iter().enumerate() {
        let g = e.1 as u64;
        if g < at || g >= end {
            continue;
        }
        let next = tr.pcmap.get(k + 1).map_or(tr.code.len() as u32, |n| n.0);
        marks.push((e.0, g));
        asm += &format!("// guest {g:#x}\n");
        for w in e.0..next {
            asm += &format!(".inst {:#010x}\n", tr.code[w as usize]);
        }
    }
    let dir = std::env::temp_dir().join(format!("recomp-hostdis-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let (s, o) = (dir.join("a.s"), dir.join("a.o"));
    std::fs::write(&s, asm).map_err(|e| e.to_string())?;
    let ok = std::process::Command::new("clang").args(["-c", "-target", "arm64-apple-macos", "-o"]).arg(&o).arg(&s).status().map_err(|e| e.to_string())?;
    if !ok.success() {
        return Err("clang failed".into());
    }
    let out = std::process::Command::new("objdump").args(["-d", "--no-show-raw-insn"]).arg(&o).output().map_err(|e| e.to_string())?;
    let text = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = text.lines().filter(|l| l.contains(':') && l.starts_with(' ')).collect();
    let mut li = 0;
    let base = marks.first().map_or(0, |m| m.0);
    for (k, &(w, g)) in marks.iter().enumerate() {
        let i = ips.iter().find(|i| i.ip() == g);
        println!("{g:#x}  {}", i.map_or(String::new(), |i| i.to_string()));
        let next = marks.get(k + 1).map_or(u32::MAX, |m| m.0);
        let words = tr.pcmap.iter().find(|e| e.0 == w).map(|_| ()).map_or(0, |_| 0);
        let _ = words;
        let count = if next == u32::MAX { lines.len() - li } else { (next - w) as usize };
        for l in &lines[li..(li + count).min(lines.len())] {
            println!("        {}", l.split_once(':').map_or(*l, |x| x.1).trim());
        }
        li += count;
        let _ = base;
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("inventory") if a.len() >= 2 => inventory(Path::new(&a[1]), a.get(2).map_or("eboot.bin", String::as_str)),
        Some("difftest") if a.len() >= 2 => difftest(&a[1..]),
        Some("coverage") if a.len() >= 2 => coverage(Path::new(&a[1])),
        Some("lift") if a.len() >= 2 => lift_hex(&a[1..]),
        Some("translate") if a.len() >= 2 => translate(&a[1..]),
        Some("dis") if a.len() >= 4 => dis(&a[1..]),
        Some("imm") if a.len() >= 5 => imm(&a[1..]),
        Some("bytes") if a.len() >= 4 => bytes(&a[1..]),
        Some("refs") if a.len() >= 4 => refs(&a[1..]),
        Some("hostdis") if a.len() >= 4 => hostdis(&a[1..]),
        Some("guestpc") if a.len() >= 4 => guestpc(&a[1..]),
        Some("symbols") if a.len() >= 3 => symbols(&a[1..]),
        Some("relocs") if a.len() >= 3 => {
            let img = recomp::image::Image::from_file(read_module(Path::new(&a[1]), &a[2]).unwrap()).unwrap();
            let at = a.get(3).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
            for (a, b) in &img.writable {
                eprintln!("writable {a:#x}..{b:#x} ({} KiB)", (b - a) >> 10);
            }
            for r in img.relocs.iter().filter(|r| at.is_none_or(|x| x == r.offset)) {
                println!("{:#x} {:?} {:+#x} {}", r.offset, r.symbol, r.addend, r.name);
            }
            Ok(())
        }
        Some("fntest") if a.len() >= 2 => fntest(&a[1..]),
        Some("patches") if a.len() >= 2 => patches(&a[1..]),
        Some("expect") if a.len() >= 4 => expect(&a[1..]),
        _ => Err([
            "usage: recomp inventory <game archive|folder|module> [module path]",
            "       recomp coverage <game>",
            "       recomp difftest <game> [--module M|all] [--only MNEMONIC] [--per N] [--states N] [--seed N] [--oracle PATH]",
            "       recomp translate <game> [--module M|all] [--title ID (with its patches)]",
            "       recomp patches <game> [title ID]  (the title files; that title's patches checked against the game)",
            "       recomp expect <game> <module> <hex address> [length]  (a patch's `expect` line)",
            "       recomp fntest <game> [--module M] [--skip N] [--limit N] [--states N] [--seed N] [--only ADDR]",
            "       recomp dis <game> <module> <hex address> [count] [back]",
            "       recomp imm <game> <module> <hex mask> <hex value>  (instructions with an immediate i: i & mask == value)",
            "       recomp bytes <game> <module> <hex bytes>|'\"text\"'  (where the image holds them)",
            "       recomp refs <game> <module> <hex address>...  (instructions with a memory operand there)",
            "       recomp hostdis <game> <module> <hex address> [count]",
            "       recomp guestpc <game> <module> <hex offset of translated code>...",
            "       recomp relocs <game> <module> [hex offset]",
            "env: RECOMP_DUMP, RECOMP_TIME, RECOMP_TIMEOUT_MS, RECOMP_PROGRESS (fntest); RECOMP_X87_SEED (difftest)",
        ]
        .join("\n")),
    };
    if let Err(e) = r {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn inventory(src: &Path, member: &str) -> Result<(), String> {
    let t = std::time::Instant::now();
    let img = recomp::image::Image::from_file(read_module(src, member)?)?;
    let inv = recomp::inventory::take(&img)?;
    print!("{}", inv.report());
    println!("(analysed in {:.2?})", t.elapsed());
    Ok(())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn difftest(a: &[String]) -> Result<(), String> {
    let src = Path::new(&a[0]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|p| a.get(p + 1)).cloned();
    let member = opt("--module").unwrap_or_else(|| "eboot.bin".into());
    let per: usize = opt("--per").and_then(|v| v.parse().ok()).unwrap_or(4);
    let states: usize = opt("--states").and_then(|v| v.parse().ok()).unwrap_or(16);
    let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(0x9e37_79b9);
    let oracle = opt("--oracle").map(std::path::PathBuf::from).unwrap_or_else(|| {
        let exe = std::env::current_exe().unwrap();
        exe.parent().unwrap().parent().unwrap().join("x86_64-apple-darwin/release/recomp-oracle")
    });
    let members = if member == "all" { game_modules(src)? } else { member.split(',').map(String::from).collect() };
    let mut insns = Vec::new();
    for m in &members {
        let img = recomp::image::Image::from_file(read_module(src, m)?).map_err(|e| format!("{m}: {e}"))?;
        let n = img.instructions().map_err(|e| format!("{m}: {e}"))?;
        eprintln!("{m}: {} instructions", n.len());
        insns.extend(n);
    }
    // `--hex <bytes>,<bytes>...`: these instructions instead of the title's.
    if let Some(list) = opt("--hex") {
        insns = list
            .split(',')
            .map(|h| {
                let bytes: Vec<u8> = (0..h.len() / 2).filter_map(|k| u8::from_str_radix(&h[2 * k..2 * k + 2], 16).ok()).collect();
                iced_x86::Decoder::with_ip(64, &bytes, recomp::state::TEST_RIP, iced_x86::DecoderOptions::NONE).decode()
            })
            .collect();
    }
    let mut o = recomp::difftest::Oracle::spawn(&oracle).map_err(|e| format!("{}: {e}", oracle.display()))?;
    let t = std::time::Instant::now();
    let tally = recomp::difftest::run_tests(&mut o, &insns, per, states, opt("--only").as_deref(), seed);
    let (mut pass, mut fail, mut unsup, mut forms) = (0, 0, 0, 0);
    let mut rows: Vec<_> = tally.iter().collect();
    rows.sort_by_key(|(_, t)| std::cmp::Reverse((t.fail > 0, t.unsupported == 0, t.samples)));
    for (m, t) in &rows {
        pass += t.pass;
        fail += t.fail;
        unsup += t.unsupported;
        forms += t.samples;
        let status = if t.fail > 0 { "FAIL" } else if t.unsupported > 0 { "todo" } else { "ok" };
        println!("{status:4} {m:<14} samples {:>3} states {:>5} pass {:>5} fail {:>4} unsupported {:>3}", t.samples, t.states, t.pass, t.fail, t.unsupported);
        if let Some(f) = &t.first_failure {
            println!("     first failure: {}", f.trim_end().replace('\n', "\n     "));
        }
        if t.fail == 0 {
            if let Some(u) = &t.first_unsupported {
                println!("     unsupported: {u}");
            }
        }
    }
    let ok = rows.iter().filter(|(_, t)| t.fail == 0 && t.unsupported == 0).count();
    println!("mnemonics {} (all passing {ok}), forms {forms}; states pass {pass}, fail {fail}; unsupported forms {unsup} ({:.1?})", rows.len(), t.elapsed());
    Ok(())
}

/// `recomp fntest <game> [--module M] [--limit N] [--states N] [--seed N] [--only ADDR]`:
/// whole functions of a module run translated and under x86, compared.
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn fntest(a: &[String]) -> Result<(), String> {
    let src = Path::new(&a[0]);
    let opt = |k: &str| a.iter().position(|x| x == k).and_then(|p| a.get(p + 1)).cloned();
    let member = opt("--module").unwrap_or_else(|| "sce_module/libc.prx".into());
    let limit: usize = opt("--limit").and_then(|v| v.parse().ok()).unwrap_or(usize::MAX);
    let states: usize = opt("--states").and_then(|v| v.parse().ok()).unwrap_or(8);
    let seed: u64 = opt("--seed").and_then(|v| v.parse().ok()).unwrap_or(0x9e37_79b9);
    let only = opt("--only").and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok());
    let exe = std::env::current_exe().unwrap();
    let oracle = exe.parent().unwrap().parent().unwrap().join("x86_64-apple-darwin/release/recomp-oracle");
    let mut o = recomp::difftest::Oracle::spawn(&oracle).map_err(|e| format!("{}: {e}", oracle.display()))?;
    let img = recomp::image::Image::from_file(read_module(src, &member)?)?;
    let t = std::time::Instant::now();
    let mut l = recomp::fntest::load(img, &mut o)?;
    let skip: usize = opt("--skip").and_then(|v| v.parse().ok()).unwrap_or(0);
    let r = recomp::fntest::run(&mut l, &mut o, skip, limit, states, seed, only);
    for f in &r.failures {
        println!("FAIL {f}");
    }
    println!(
        "{member}: {} functions called {} times; same in both: {:?}; where Rosetta isn't x86 {}; not comparable (clock or cpuid {}, jumped outside the code {}, wrote over the oracle {}, the oracle died {}); ended differently {}, state differed {} ({} functions) in {:.1?}",
        r.functions, r.calls, r.same, r.rosetta, r.read_host, r.outside_code, r.clobbered, r.oracle_died, r.ended_differently, r.differed, r.failing_functions, t.elapsed()
    );
    Ok(())
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn fntest(_: &[String]) -> Result<(), String> {
    Err("fntest runs on arm64 macOS".into())
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
fn difftest(_: &[String]) -> Result<(), String> {
    Err("difftest runs on arm64 macOS".into())
}

/// `recomp lift <hex bytes> [rip]`: one instruction's translation, disassembled (all flags live).
fn lift_hex(a: &[String]) -> Result<(), String> {
    let hex: String = a[0].chars().filter(|c| c.is_ascii_hexdigit()).collect();
    let bytes: Vec<u8> = (0..hex.len() / 2).map(|k| u8::from_str_radix(&hex[2 * k..2 * k + 2], 16).unwrap()).collect();
    let rip = a.get(1).and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()).unwrap_or(recomp::state::TEST_RIP);
    let i = iced_x86::Decoder::with_ip(64, &bytes, rip, iced_x86::DecoderOptions::NONE).decode();
    println!("{i}");
    let mut asm = recomp::a64::Asm::new();
    recomp::lift::Lifter::new(&mut asm, recomp::state::flag::ARITH).lift(&i).map_err(|e| e.0)?;
    asm.finish()?;
    let dir = std::env::temp_dir().join(format!("recomp-lift-{}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let src: Vec<String> = asm.code.iter().map(|w| format!(".inst {w:#010x}")).collect();
    std::fs::write(dir.join("l.s"), src.join("\n") + "\n").map_err(|e| e.to_string())?;
    let ok = std::process::Command::new("clang").args(["-c", "-arch", "arm64", "-x", "assembler"]).arg(dir.join("l.s")).arg("-o").arg(dir.join("l.o")).status().map_err(|e| e.to_string())?;
    if ok.success() {
        let out = std::process::Command::new("otool").args(["-tv"]).arg(dir.join("l.o")).output().map_err(|e| e.to_string())?;
        for l in String::from_utf8_lossy(&out.stdout).lines().skip(2) {
            println!("  {}", l.split_once('\t').map_or(l, |x| x.1));
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    Ok(())
}
