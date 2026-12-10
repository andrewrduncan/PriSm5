//! PNG files: the programs' own windows (`--shot <file>`: checks of the layout), 8-bit RGB, and
//! icons (8-bit RGBA).

fn crc32(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
        }
    }
    !c
}

fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// RGB rows (top first, `w * 3` bytes each) as a PNG file.
pub fn rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    encode(w, h, rgb, 3)
}

/// RGBA rows (top first, `w * 4` bytes each) as a PNG file.
pub fn rgba(w: u32, h: u32, rgba: &[u8]) -> Vec<u8> {
    encode(w, h, rgba, 4)
}

fn encode(w: u32, h: u32, px: &[u8], channels: usize) -> Vec<u8> {
    let mut raw = Vec::with_capacity((w as usize * channels + 1) * h as usize);
    for row in px.chunks(w as usize * channels) {
        raw.push(0);
        raw.extend_from_slice(row);
    }
    let mut out = b"\x89PNG\r\n\x1a\n".to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&w.to_be_bytes());
    ihdr.extend_from_slice(&h.to_be_bytes());
    ihdr.extend_from_slice(&[8, if channels == 4 { 6 } else { 2 }, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    chunk(&mut out, b"IDAT", &miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6));
    chunk(&mut out, b"IEND", &[]);
    out
}

#[cfg(test)]
mod tests {
    #[test]
    fn crc_of_iend() {
        // (Every PNG's IEND chunk ends with this CRC.)
        assert_eq!(super::crc32(b"IEND"), 0xAE42_6082);
    }
}
