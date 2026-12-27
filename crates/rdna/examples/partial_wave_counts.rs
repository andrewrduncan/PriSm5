//! Read-only partial-wave candidate census for saved shader stores and raw instruction captures.
use std::{
    collections::HashSet,
    hash::{Hash, Hasher},
};

fn hash(words: &[u32]) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    words.hash(&mut h);
    h.finish()
}
fn words(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let table = args.next().expect("selection table, then saved code paths");
    let mut shapes = std::collections::HashMap::<u64, Vec<(String, [u32; 3], bool, bool)>>::new();
    for line in std::fs::read_to_string(table)?.lines().skip(1) {
        let fields: Vec<_> = line.split('\t').collect();
        let h = u64::from_str_radix(fields[1], 16)?;
        let dims: Vec<u32> = fields[2]
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()?;
        shapes.entry(h).or_default().push((
            fields[0].into(),
            dims.try_into().map_err(|_| "bad group shape")?,
            fields[3] == "64",
            fields.get(4).is_none_or(|v| *v == "1"),
        ));
    }
    let mut seen = HashSet::new();
    let (mut records, mut programs, mut configs) = (0u64, 0u64, 0u64);
    println!("game\thash\tgroup\twave\tbefore\tafter\tsource");
    for path in args {
        let bytes = std::fs::read(&path)?;
        let mut at = 0;
        while at < bytes.len() {
            let raw = path.ends_with(".bin");
            let (h, code) = if raw {
                if bytes.len() % 4 != 0 {
                    return Err(format!("unaligned raw capture: {path}").into());
                }
                at = bytes.len();
                let w = words(&bytes);
                (hash(&w), w)
            } else {
                let head = bytes
                    .get(at..at + 12)
                    .ok_or("truncated saved-code header")?;
                let h = u64::from_le_bytes(head[..8].try_into()?);
                let n = u32::from_le_bytes(head[8..].try_into()?) as usize;
                let end = at
                    .checked_add(12)
                    .and_then(|a| a.checked_add(n.checked_mul(4)?))
                    .ok_or("code size overflow")?;
                let w = words(bytes.get(at + 12..end).ok_or("truncated saved program")?);
                at = end;
                if hash(&w) != h {
                    return Err(format!("saved-code hash mismatch: {path}").into());
                }
                (h, w)
            };
            records += 1;
            if !seen.insert(h) {
                continue;
            }
            let insts =
                rdna::decode_program(&code).map_err(|e| format!("decode {h:016x}: {e:?}"))?;
            programs += 1;
            if let Some(specs) = shapes.get(&h) {
                for (game, shape, wave64, before) in specs {
                    let selected =
                        rdna::translate::partial_wave::needs_lanes(&insts, *wave64, *shape);
                    println!(
                        "{game}\t{h:016x}\t{},{},{}\t{}\t{}\t{}\t{path}",
                        shape[0],
                        shape[1],
                        shape[2],
                        if *wave64 { 64 } else { 32 },
                        *before as u8,
                        selected as u8
                    );
                    configs += 1;
                }
            }
        }
    }
    eprintln!("records={records} unique_programs={programs} configurations_examined={configs}");
    Ok(())
}
