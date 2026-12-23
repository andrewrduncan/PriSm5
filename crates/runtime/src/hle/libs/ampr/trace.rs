//! `DS_APR_TRACE=1`: a log line per APR submission: what it read from where to where, a hash of
//! the bytes that arrived, and the events and words that report it done. The bytes are hashed
//! again just before each such report: a difference means something else wrote there meanwhile.
//! Two launches' lines can then be compared (the files, places and hashes don't depend on time).

use std::fmt::Write;
use std::sync::OnceLock;

pub(super) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_APR_TRACE").ok().as_deref() == Some("1"))
}

struct Read {
    path: String,
    offset: u64,
    dest: u64,
    size: u64,
    hash: u64,
}

/// One submission's reads and reports (empty, and free, unless `on`).
#[derive(Default)]
pub(super) struct Trace {
    /// Reads not yet reported done.
    waiting: Vec<Read>,
    text: String,
    changed: usize,
}

/// FNV-1a over 64-bit words, the last one filled up with zeros.
fn hash(bytes: &[u8]) -> u64 {
    bytes.chunks(8).fold(0xCBF2_9CE4_8422_2325, |h, c| {
        let mut w = [0; 8];
        w[..c.len()].copy_from_slice(c);
        (h ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01B3)
    })
}

/// The bytes a read has just put at `dest`.
fn hash_at(dest: u64, size: u64) -> u64 {
    hash(unsafe { std::slice::from_raw_parts(dest as *const u8, size as usize) })
}

impl Trace {
    /// A read that has been carried out. A read over an earlier one's place replaces it.
    pub(super) fn read(&mut self, path: &str, offset: u64, dest: u64, size: u64) {
        if size == 0 {
            return;
        }
        self.waiting.retain(|r| r.dest >= dest + size || dest >= r.dest + r.size);
        let hash = hash_at(dest, size);
        let _ = write!(self.text, " {path}[{offset:#x}+{size:#x}]>{dest:#x}={hash:016x}");
        self.waiting.push(Read { path: path.into(), offset, dest, size, hash });
    }

    /// The submission is about to report (`what`) the reads so far done.
    pub(super) fn report(&mut self, what: std::fmt::Arguments) {
        for r in std::mem::take(&mut self.waiting) {
            let now = hash_at(r.dest, r.size);
            if now != r.hash {
                self.changed += 1;
                crate::warn!("apr-trace: {}[{:#x}+{:#x}] at {:#x} changed before it was reported done: {:016x}, now {now:016x}", r.path, r.offset, r.size, r.dest, r.hash);
            }
        }
        let _ = write!(self.text, " {what}");
    }

    pub(super) fn end(mut self, id: u32, res: i32) {
        self.report(format_args!("end {res:#x}"));
        crate::info!("apr-trace: #{id}{}", self.text);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_changed_before_the_report_are_found() {
        let mut a = [7u8; 40];
        let at = a.as_mut_ptr() as u64;
        let mut t = Trace::default();
        t.read("/app0/a", 0, at, 20);
        t.read("/app0/b", 0, at + 20, 20);
        unsafe { (at as *mut u8).add(39).write_volatile(8) };
        t.report(format_args!("event 1"));
        assert_eq!((t.changed, t.waiting.len()), (1, 0));
        // (Reported already: a later change is the title's own.)
        unsafe { (at as *mut u8).write_volatile(8) };
        t.report(format_args!("event 2"));
        assert_eq!(t.changed, 1);
    }

    #[test]
    fn a_read_over_an_earlier_one_replaces_it() {
        let mut a = [1u8; 32];
        let at = a.as_mut_ptr() as u64;
        let mut t = Trace::default();
        t.read("/app0/a", 0, at, 16);
        unsafe { (at as *mut u8).add(8).write_volatile(2) };
        t.read("/app0/b", 0, at + 8, 16);
        t.report(format_args!("end"));
        assert_eq!(t.changed, 0);
        assert_ne!(hash(&[1, 2]), hash(&[2, 1]));
    }
}
