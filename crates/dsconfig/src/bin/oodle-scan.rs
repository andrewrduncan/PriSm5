//! Read-only scan of the unpacked file bytes in a .zar. Oodle framing
//! follows the existing ps5pkg/kraken.rs parser and decoder type assignments
//! documented by ooz (https://github.com/powzix/ooz, referenced in the
//! existing Kraken decoder). Mermaid and Selkie share type
//! 10; Leviathan is 12. Only type 6 has a decoder in this repository.
use dsconfig::zar::ZarArchive;
use std::io::{self, Write};
use std::path::Path;

const QUANTUM: usize = 256 << 10;
const SLICE: usize = 64 << 10;
const WINDOW: usize = 8 << 20;
const LOOKAHEAD: usize = 3 * (QUANTUM + 6);
const HIGH_ENTROPY: f64 = 7.90;

#[derive(Clone, Copy, Debug)]
struct Block {
    kind: u8,
    len: usize,
    compressed: bool,
}

// A compressed quantum has a 3-byte length and optional 3-byte checksum.
// Stored and memset quanta cannot establish codec identity on their own.
fn block(data: &[u8]) -> Option<Block> {
    let [first, second, ..] = data else { return None };
    let kind = second & 0x7f;
    if first & 0x3f != 0x0c || !matches!(kind, 6 | 10 | 12) {
        return None;
    }
    let (len, compressed) = if first & 0x40 != 0 {
        (2 + QUANTUM, false)
    } else {
        let [a, b, c] = data.get(2..5)? else { return None };
        let header = u32::from_be_bytes([0, *a, *b, *c]);
        if header >> 20 != 0 {
            return None;
        }
        let size = (header & 0x3ffff) as usize;
        if size == 0x3ffff {
            if header >> 18 != 1 {
                return None;
            }
            (6, false)
        } else {
            (5 + if second & 0x80 != 0 { 3 } else { 0 } + size + 1, true)
        }
    };
    (len <= data.len()).then_some(Block { kind, len, compressed })
}

// Three consecutive valid, matching block headers are much stronger
// evidence than a lone two-byte magic in hundreds of GiB of random data.
// This is still framing evidence, not a successful payload decode.
fn chain(data: &[u8], first: Block) -> bool {
    let mut offset = first.len;
    for _ in 0..2 {
        let Some(next) = block(&data[offset..]) else { return false };
        if next.kind != first.kind {
            return false;
        }
        offset += next.len;
    }
    true
}

// The decoder's long-form entropy array carries an explicit output length.
// If it occupies the entire quantum we can also validate odd-sized streams.
fn entropy_output(payload: &[u8]) -> Option<usize> {
    if payload.len() < 5 || !matches!(payload[0] >> 4, 2 | 4) {
        return None;
    }
    let bits = u32::from_be_bytes(payload[1..5].try_into().ok()?);
    let source = (bits & 0x3ffff) as usize;
    let output = ((((bits >> 18) | (payload[0] as u32) << 14) & 0x3ffff) + 1) as usize;
    (source + 5 == payload.len() && output <= QUANTUM / 2 && output > payload.len()).then_some(output)
}

fn kraken(data: &[u8], b: Block, out: &mut [u8]) -> bool {
    if b.kind != 6 || !b.compressed {
        return false;
    }
    let start = 5 + if data[1] & 0x80 != 0 { 3 } else { 0 };
    let payload = &data[start..b.len];
    if payload.len() < 4 {
        return false;
    }
    // Most incidental headers can be eliminated by the first newLZ chunk's
    // size/mode before attempting the full decoder.
    if payload[0] & 0x80 != 0 {
        let word = u32::from_be_bytes([0, payload[0], payload[1], payload[2]]);
        let size = (word & 0x7ffff) as usize;
        if size + 3 > payload.len() || (word >> 19) & 15 > 1 || size > QUANTUM / 2 {
            return false;
        }
    }
    // A stream does not carry its exact output length. Try full quanta and
    // common asset block sizes, excluding stored copies as validation.
    for len in entropy_output(payload).into_iter().chain([QUANTUM, 128 << 10, 64 << 10, 32 << 10, 16 << 10, 8 << 10, 4 << 10, 2 << 10, 1 << 10]) {
        if payload.len() < len && ps5pkg::decompress_kraken_stream(&data[..b.len], &mut out[..len]).is_ok() {
            return true;
        }
    }
    false
}

#[derive(Default)]
struct Scan {
    confirmed: u64,
    framed: [u64; 3],
    headers: [u64; 3],
    next: Option<(u64, u8)>,
}

fn kind_index(kind: u8) -> usize {
    match kind { 6 => 0, 10 => 1, 12 => 2, _ => unreachable!() }
}

impl Scan {
    fn window(&mut self, data: &[u8], core: usize, base: u64, out: &mut [u8]) {
        let mut at = self.next.map_or(0, |(next, _)| next.saturating_sub(base) as usize);
        while at < core {
            let continuing = self.next.filter(|&(next, _)| next == base + at as u64);
            if continuing.is_none() {
                // A restart block is the start of a self-framed stream.
                let Some(skip) = data[at..core].iter().position(|&b| b == 0x8c || b == 0xcc) else { break };
                at += skip;
            }
            let bytes = &data[at..];
            let Some(b) = block(bytes) else {
                self.next = None;
                at += 1;
                continue;
            };
            let k = kind_index(b.kind);
            self.headers[k] += 1;
            let confirmed = kraken(bytes, b, out);
            let continued = continuing.is_some_and(|(_, kind)| kind == b.kind);
            if confirmed || continued || chain(bytes, b) {
                if confirmed {
                    self.confirmed += b.len as u64;
                } else {
                    self.framed[k] += b.len as u64;
                }
                at += b.len;
                self.next = Some((base + at as u64, b.kind));
            } else {
                self.next = None;
                at += 1;
            }
        }
    }

    fn oodle(&self) -> u64 {
        self.confirmed + self.framed.iter().sum::<u64>()
    }
}

struct Row {
    path: String,
    bytes: u64,
    high: u64,
    zstd: u64,
    scan: Scan,
}

fn entropy(data: &[u8], nlogn: &[f64]) -> f64 {
    let mut counts = [0usize; 256];
    for &b in data { counts[b as usize] += 1; }
    let n = data.len();
    (nlogn[n] - counts.into_iter().map(|c| nlogn[c]).sum::<f64>()) / n as f64
}

fn percent(n: u64, d: u64) -> f64 {
    100.0 * n as f64 / d.max(1) as f64
}

fn scan_file(a: &ZarArchive, path: String, compressor: &mut zstd::bulk::Compressor<'_>, nlogn: &[f64], buffer: &mut Vec<u8>, compressed: &mut Vec<u8>, output: &mut [u8]) -> io::Result<Row> {
    let node = a.lookup(&path).ok_or_else(|| io::Error::other("archive entry missing"))?;
    let bytes = a.file_size(node);
    let mut row = Row { path, bytes, high: 0, zstd: 0, scan: Scan::default() };
    let mut base = 0;
    let mut carried = 0;
    let mut progress = std::time::Instant::now();
    while base < bytes {
        let core = (bytes - base).min(WINDOW as u64) as usize;
        let count = (bytes - base).min((WINDOW + LOOKAHEAD) as u64) as usize;
        buffer.resize(count, 0);
        let got = a.read_at(node, base + carried as u64, &mut buffer[carried..])?;
        if got != count - carried {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "short archive read"));
        }
        row.scan.window(buffer, core, base, output);
        for slice in buffer[..core].chunks(SLICE) {
            if entropy(slice, nlogn) >= HIGH_ENTROPY {
                row.high += slice.len() as u64;
            }
            compressed.clear();
            row.zstd += compressor.compress_to_buffer(slice, compressed)? as u64;
        }
        carried = count - core;
        buffer.copy_within(core..count, 0);
        base += core as u64;
        if progress.elapsed().as_secs() >= 30 {
            eprintln!("file progress {:.2}/{:.2} GiB; decoded Kraken {} bytes, framed {} bytes", base as f64 / 1073741824.0, bytes as f64 / 1073741824.0, row.scan.confirmed, row.scan.framed.iter().sum::<u64>());
            progress = std::time::Instant::now();
        }
    }
    Ok(row)
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let archive = args.next().ok_or("usage: oodle-scan ARCHIVE.zar OUTPUT.tsv")?;
    let output_file = args.next().ok_or("usage: oodle-scan ARCHIVE.zar OUTPUT.tsv")?;
    if args.next().is_some() { return Err("usage: oodle-scan ARCHIVE.zar OUTPUT.tsv".into()); }
    let a = ZarArchive::open(Path::new(&archive))?;
    if Path::new(&output_file).exists() { return Err("output already exists".into()); }
    let root = a.lookup("").ok_or("archive root missing")?;
    let files = a.files_under(root);
    let mut report = io::BufWriter::new(std::fs::OpenOptions::new().write(true).create_new(true).open(output_file)?);
    writeln!(report, "bytes\toodle_bytes\tkraken_decoded_bytes\tkraken_framed_bytes\tmermaid_selkie_framed_bytes\tleviathan_framed_bytes\thigh_entropy_bytes\tzstd_level1_bytes\tkraken_headers\tmermaid_selkie_headers\tleviathan_headers\tpath")?;
    let nlogn: Vec<f64> = (0..=SLICE).map(|n| if n == 0 { 0.0 } else { n as f64 * (n as f64).log2() }).collect();
    let mut compressor = zstd::bulk::Compressor::new(1)?;
    let mut buffer = Vec::with_capacity(WINDOW + LOOKAHEAD);
    let mut compressed = Vec::with_capacity(zstd::zstd_safe::compress_bound(SLICE));
    let mut output = vec![0; QUANTUM];
    let mut rows = Vec::new();
    let mut total = Row { path: "TOTAL".into(), bytes: 0, high: 0, zstd: 0, scan: Scan::default() };
    let mut progress = std::time::Instant::now();
    for (i, path) in files.iter().enumerate() {
        let r = scan_file(&a, path.clone(), &mut compressor, &nlogn, &mut buffer, &mut compressed, &mut output)?;
        total.bytes += r.bytes;
        total.high += r.high;
        total.zstd += r.zstd;
        total.scan.confirmed += r.scan.confirmed;
        for k in 0..3 {
            total.scan.framed[k] += r.scan.framed[k];
            total.scan.headers[k] += r.scan.headers[k];
        }
        writeln!(report, "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}", r.bytes, r.scan.oodle(), r.scan.confirmed, r.scan.framed[0], r.scan.framed[1], r.scan.framed[2], r.high, r.zstd, r.scan.headers[0], r.scan.headers[1], r.scan.headers[2], r.path.replace(['\t', '\n', '\r'], " "))?;
        rows.push(r);
        if progress.elapsed().as_secs() >= 30 {
            report.flush()?;
            eprintln!("{} / {} files, {:.2} GiB scanned, {:.3} MiB decoded Kraken, {:.3} MiB framed", i + 1, files.len(), total.bytes as f64 / 1073741824.0, total.scan.confirmed as f64 / 1048576.0, total.scan.framed.iter().sum::<u64>() as f64 / 1048576.0);
            progress = std::time::Instant::now();
        }
    }
    report.flush()?;
    rows.sort_by_key(|r| std::cmp::Reverse(r.bytes));
    println!("{} files. Oodle = decoded Kraken plus structurally corroborated framing, not lone header matches.", rows.len());
    println!("GiB\tOodle %\tDecoded Kraken %\tHigh entropy %\tZstd level1 %\tFile");
    for r in rows.iter().take(30).chain(std::iter::once(&total)) {
        println!("{:.3}\t{:.5}\t{:.5}\t{:.2}\t{:.2}\t{}", r.bytes as f64 / 1073741824.0, percent(r.scan.oodle(), r.bytes), percent(r.scan.confirmed, r.bytes), percent(r.high, r.bytes), percent(r.zstd, r.bytes), r.path);
    }
    println!("TOTAL bytes={} kraken_decoded={} kraken_framed={} mermaid_selkie_framed={} leviathan_framed={} high_entropy={} zstd_level1={} candidate_headers={:?}", total.bytes, total.scan.confirmed, total.scan.framed[0], total.scan.framed[1], total.scan.framed[2], total.high, total.zstd, total.scan.headers);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("oodle-scan: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_odd_sized_kraken_entropy_stream() {
        // Existing synthetic ps5pkg single-symbol Huffman fixture, wrapped
        // in a restart header and the eight-byte quantum length.
        let data = [0x8c, 6, 0, 0, 7, 0x20, 0x0f, 0x9c, 0, 3, 0, 0x40, 0];
        let mut scan = Scan::default();
        let mut output = vec![0xee; QUANTUM];
        scan.window(&data, data.len(), 0, &mut output);
        assert_eq!(scan.confirmed, data.len() as u64);
        assert_eq!(&output[..1000], &[0; 1000]);
    }

    #[test]
    fn unsupported_codec_requires_three_adjacent_headers() {
        let mut output = vec![0; QUANTUM];
        let mut data = vec![0x8c, 10, 0x07, 0xff, 0xff, 17];
        let mut scan = Scan::default();
        scan.window(&data, data.len(), 0, &mut output);
        assert_eq!(scan.oodle(), 0);
        data.extend([0x0c, 10, 0x07, 0xff, 0xff, 17]);
        data.extend([0x0c, 10, 0x07, 0xff, 0xff, 17]);
        let mut scan = Scan::default();
        scan.window(&data, 8, 0, &mut output);
        scan.window(&data[8..], data.len() - 8, 8, &mut output);
        assert_eq!(scan.framed, [0, 18, 0]);
        assert_eq!(scan.confirmed, 0);
    }

    #[test]
    fn archive_scan_counts_a_stream_crossing_the_window() {
        let dir = std::env::temp_dir().join(format!("oodle-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let source = dir.join("files");
        std::fs::create_dir_all(&source).unwrap();
        let mut contents = vec![0; WINDOW + 64];
        let stream = [0x8c, 6, 0, 0, 7, 0x20, 0x0f, 0x9c, 0, 3, 0, 0x40, 0];
        contents[WINDOW - 4..WINDOW - 4 + stream.len()].copy_from_slice(&stream);
        std::fs::write(source.join("asset.bin"), &contents).unwrap();
        let path = dir.join("test.zar");
        dsconfig::zar::write_folder(&source, &path, 1, 2, &|_, _| true).unwrap();
        let a = ZarArchive::open(&path).unwrap();
        let table: Vec<f64> = (0..=SLICE).map(|n| if n == 0 { 0.0 } else { n as f64 * (n as f64).log2() }).collect();
        let mut compressed = Vec::with_capacity(zstd::zstd_safe::compress_bound(SLICE));
        let row = scan_file(&a, "asset.bin".into(), &mut zstd::bulk::Compressor::new(1).unwrap(),
            &table, &mut Vec::new(), &mut compressed, &mut vec![0; QUANTUM]).unwrap();
        assert_eq!(row.bytes, contents.len() as u64);
        assert_eq!(row.scan.confirmed, stream.len() as u64);
        assert_eq!(row.scan.oodle(), stream.len() as u64);
        assert_eq!(row.high, 0);
        assert!(row.zstd < row.bytes);
        drop(a);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn entropy_extremes() {
        let table: Vec<f64> = (0..=SLICE).map(|n| if n == 0 { 0.0 } else { n as f64 * (n as f64).log2() }).collect();
        assert_eq!(entropy(&vec![17; SLICE], &table), 0.0);
        let uniform: Vec<_> = (0..SLICE).map(|i| i as u8).collect();
        assert!((entropy(&uniform, &table) - 8.0).abs() < 1e-12);
    }
}
