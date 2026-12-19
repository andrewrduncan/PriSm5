//! Positioned reads of the package file: no shared seek cursor, so many threads read at once.

use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

/// File handles kept for reads from several threads at once (Windows serializes the reads of one
/// synchronous handle; on Unix one handle would do, the pool costs nothing).
const HANDLES: usize = 16;

/// An error for a package that is not usable as it is: damaged, cut short or not a package.
pub(crate) fn bad(why: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("not a usable PS5 package: {why}"))
}

/// An error for a package of a kind this reader does not read.
pub(crate) fn unsupported(why: impl std::fmt::Display) -> io::Error {
    io::Error::new(io::ErrorKind::Unsupported, format!("unsupported PS5 package: {why}"))
}

/// The package file, read at offsets.
pub(crate) struct Source {
    path: PathBuf,
    len: u64,
    handles: Mutex<Vec<File>>,
}

impl Source {
    pub fn open(path: &Path) -> io::Result<(Source, std::fs::Metadata)> {
        let f = File::open(path)?;
        let md = f.metadata()?;
        if !md.is_file() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "not a file"));
        }
        Ok((Source { path: path.to_path_buf(), len: md.len(), handles: Mutex::new(vec![f]) }, md))
    }

    pub fn len(&self) -> u64 {
        self.len
    }

    fn with_handle<T>(&self, f: impl FnOnce(&File) -> io::Result<T>) -> io::Result<T> {
        let h = self.handles.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let h = match h {
            Some(h) => h,
            None => File::open(&self.path)?,
        };
        let r = f(&h);
        let mut pool = self.handles.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < HANDLES {
            pool.push(h);
        }
        r
    }

    /// Fills `buf` from offset `off` of the file.
    pub fn read_exact_at(&self, buf: &mut [u8], off: u64) -> io::Result<()> {
        if buf.is_empty() {
            return Ok(());
        }
        if off.checked_add(buf.len() as u64).is_none_or(|end| end > self.len) {
            return Err(bad(format!(
                "a read at 0x{off:X} ({} bytes) goes past the end of the file (0x{:X} bytes; cut short?)",
                buf.len(),
                self.len
            )));
        }
        self.with_handle(|h| read_exact_at(h, buf, off))
    }
}

fn read_exact_at(f: &File, mut buf: &mut [u8], mut off: u64) -> io::Result<()> {
    while !buf.is_empty() {
        match pread(f, buf, off) {
            Ok(0) => return Err(bad("the file ends early (cut short?)")),
            Ok(n) => {
                buf = &mut buf[n..];
                off += n as u64;
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}

#[cfg(unix)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, off)
}

#[cfg(windows)]
fn pread(f: &File, buf: &mut [u8], off: u64) -> io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, off)
}

// Little- and big-endian field readers over a slice the caller has bounds-checked.
pub(crate) fn le16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
pub(crate) fn le32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
pub(crate) fn be16(b: &[u8], o: usize) -> u16 {
    u16::from_be_bytes([b[o], b[o + 1]])
}
pub(crate) fn be32(b: &[u8], o: usize) -> u32 {
    u32::from_be_bytes(b[o..o + 4].try_into().unwrap())
}
pub(crate) fn be64(b: &[u8], o: usize) -> u64 {
    u64::from_be_bytes(b[o..o + 8].try_into().unwrap())
}
