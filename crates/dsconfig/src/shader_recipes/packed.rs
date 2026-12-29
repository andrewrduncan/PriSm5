//! Bounded zstd transport for reviewed declarative recipe lists.
use super::*;
use std::io::{self, Read, Write};

pub const MAX_PACKED_BYTES: usize = MAX_FILE_BYTES + (1 << 20);
const MAGIC: &[u8] = &[0x28, 0xb5, 0x2f, 0xfd];

fn unpack(bytes: &[u8], limit: usize) -> io::Result<Vec<u8>> {
    if bytes.len() > MAX_PACKED_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "compressed recipe size limit"));
    }
    let mut decoder = zstd::stream::read::Decoder::new(bytes)?;
    // Reject large-window frames before the decompressor reserves their window.
    decoder.window_log_max(26)?;
    let mut out = Vec::new();
    decoder.take(limit as u64 + 1).read_to_end(&mut out)?;
    if out.len() > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expanded recipe size limit"));
    }
    Ok(out)
}

/// Reads either the original text or the checked zstd transport. Compressed
/// assets must finish decoding and pass strict row validation before any entry
/// is published, so truncation cannot silently publish a partial list.
pub fn read_asset(bytes: &[u8]) -> io::Result<(Book, ReadReport)> {
    if !bytes.starts_with(MAGIC) {
        return read(bytes);
    }
    let text = unpack(bytes, MAX_FILE_BYTES)?;
    let (book, report) = read(text.as_slice())?;
    if report.skipped != 0 || report.limited {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "invalid compressed recipe entries"));
    }
    Ok((book, report))
}

/// The checksum is part of the frame; the reader verifies it through EOF.
pub fn compress_asset(text: &[u8]) -> io::Result<Vec<u8>> {
    if text.len() > MAX_FILE_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "recipe text size limit"));
    }
    let (_, report) = read(text)?;
    if report.skipped != 0 || report.limited {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid recipe text"));
    }
    let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 19)?;
    encoder.include_checksum(true)?;
    encoder.write_all(text)?;
    encoder.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn compressed_list_is_checked_before_publication() {
        let mut encoder = zstd::stream::write::Encoder::new(Vec::new(), 1).unwrap();
        encoder.include_checksum(true).unwrap();
        encoder.write_all(b"{}\n").unwrap();
        let bytes = encoder.finish().unwrap();
        assert!(read_asset(&bytes).is_err(), "unknown entries must not become an empty success");
        assert!(unpack(&bytes, 2).is_err(), "expanded size is independently bounded");
        assert_eq!(unpack(&bytes, 3).unwrap(), b"{}\n");
        assert!(unpack(&bytes[..bytes.len()-1], 3).is_err(), "truncated checksum");
        let mut damaged = bytes;
        *damaged.last_mut().unwrap() ^= 1;
        assert!(unpack(&damaged, 3).is_err(), "checksum mismatch");
        assert!(compress_asset(b"{}\n").is_err());
    }
    #[test]
    fn empty_compressed_book_round_trips() {
        let bytes = compress_asset(b"").unwrap();
        let (book, report) = read_asset(&bytes).unwrap();
        assert!(book.is_empty());
        assert_eq!(report.skipped, 0);
    }
}
