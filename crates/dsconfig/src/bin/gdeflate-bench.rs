//! Single-thread, in-memory tile decode benchmark. Corpus files contain
//! GDB1, u32 little-endian tile count, then length-prefixed GDeflate tiles.
//! Use the same corpus for baseline and candidate. No game data is embedded.
use dsconfig::{gdeflate, zar::BLOCK};
use std::{
    fs::File,
    io::{self, Read},
    time::Instant,
};

fn corpus(path: &str) -> io::Result<Vec<Vec<u8>>> {
    let mut file = File::open(path)?;
    let mut header = [0; 8];
    file.read_exact(&mut header)?;
    if &header[..4] != b"GDB1" {
        return Err(io::Error::other("invalid corpus header"));
    }
    let count = u32::from_le_bytes(header[4..].try_into().unwrap()) as usize;
    if count == 0 || count > 65536 {
        return Err(io::Error::other("invalid corpus tile count"));
    }
    let mut tiles = Vec::with_capacity(count);
    for _ in 0..count {
        let mut length = [0; 4];
        file.read_exact(&mut length)?;
        let length = u32::from_le_bytes(length) as usize;
        if !(128..=BLOCK * 2).contains(&length) {
            return Err(io::Error::other("invalid tile length"));
        }
        let mut tile = vec![0; length];
        file.read_exact(&mut tile)?;
        tiles.push(tile);
    }
    Ok(tiles)
}

fn measure(
    name: &str,
    tiles: &[Vec<u8>],
    loops: usize,
    mut decode: impl FnMut(&[u8], &mut [u8]) -> io::Result<()>,
) -> io::Result<()> {
    let mut out = vec![0; BLOCK];
    let mut check = 0u64;
    let start = Instant::now();
    for _ in 0..loops {
        for tile in tiles {
            decode(std::hint::black_box(tile), std::hint::black_box(&mut out))?;
            check = check.wrapping_add(out[0] as u64 + out[BLOCK - 1] as u64);
        }
    }
    let secs = start.elapsed().as_secs_f64();
    let mib = (tiles.len() * BLOCK * loops) as f64 / (1024.0 * 1024.0);
    println!(
        "{name}: {mib:.1} MiB in {secs:.4} s, {:.1} MiB/s, check={check}",
        mib / secs
    );
    Ok(())
}

fn main() -> io::Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next() else {
        return Err(io::Error::other(
            "usage: gdeflate-bench CORPUS [loops] [gdeflate|zstd|both|hash]",
        ));
    };
    let loops = args
        .next()
        .map(|n| n.parse::<usize>())
        .transpose()
        .map_err(io::Error::other)?
        .unwrap_or(8);
    let mode = args.next().unwrap_or_else(|| "both".into());
    if loops == 0 || !matches!(mode.as_str(), "gdeflate" | "zstd" | "both" | "hash") {
        return Err(io::Error::other("invalid benchmark settings"));
    }
    let tiles = corpus(&path)?;
    let bytes: usize = tiles.iter().map(Vec::len).sum();
    println!(
        "{} tiles, {:.2} MiB logical, {:.2}% GDeflate stored ratio",
        tiles.len(),
        tiles.len() as f64 / 16.0,
        bytes as f64 * 100.0 / (tiles.len() * BLOCK) as f64
    );
    if mode == "hash" {
        let mut hash = dsconfig::sha::Sha256::new()?;
        let mut out = vec![0; BLOCK];
        for tile in &tiles {
            gdeflate::decode(tile, &mut out)?;
            hash.update(&out)?;
        }
        println!("decoded SHA256 {}", dsconfig::sha::hex(&hash.finish()?));
        return Ok(());
    }
    if mode != "zstd" {
        measure("gdeflate", &tiles, loops, gdeflate::decode)?;
    }
    if mode != "gdeflate" {
        // Compare identical decoded bytes. Compression is outside the timed loop.
        let mut compressor = zstd::bulk::Compressor::new(6)?;
        let mut raw = vec![0; BLOCK];
        let mut compressed = Vec::with_capacity(tiles.len());
        for tile in &tiles {
            gdeflate::decode(tile, &mut raw)?;
            compressed.push(compressor.compress(&raw)?);
        }
        let mut decoder = zstd::bulk::Decompressor::new()?;
        measure("zstd", &compressed, loops, |tile, out| {
            if decoder.decompress_to_buffer(tile, out)? != BLOCK {
                return Err(io::Error::other("wrong zstd size"));
            }
            Ok(())
        })?;
    }
    Ok(())
}
