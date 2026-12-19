//! The expanded (logical) inner PFS image, read at any offset. The stored `pfs_image.dat` is a
//! series of raw, Kraken-compressed or deduplicated blocks ("spans"); the layout file says where
//! each is stored and which logical range it expands to. Ranges no span covers read as zeros.
//! Only the spans a read touches are decoded; recently decoded ones are kept in a small cache.
//!
//! Ported from Packwright.Pkg `Reader/InnerMount.cs` (Packwright, Copyright (c) 2026 itsmemac,
//! GPL-3.0). How blocks are located and decoded follows the LibProsperoPKG 1.2 NAPS reader by
//! SvenGDK (GPL-3.0-or-later).

use crate::kraken;
use crate::io::{bad, le64, unsupported};
use crate::naps::{Layout, PackedSpan, Span, build_spans};
use crate::pfs::{OuterFile, OuterImage, PFS_MAGIC, PFS_VERSION};
use std::cell::RefCell;
use std::collections::HashMap;
use std::io;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// The two halves of a compressed span are 128 KiB each.
const CHUNK_128K: u32 = 0x20000;
/// Decoded spans kept, by default (spans are up to 256 KiB).
pub(crate) const DEFAULT_CACHE_BYTES: usize = 64 << 20;
/// Cache shards (a span goes to shard `index % SHARDS`), so threads rarely wait on one another.
const SHARDS: usize = 16;
/// Spans decoded ahead of a file read in order.
const READ_AHEAD: usize = 2;
/// Files read in order at the same time that are told apart.
const STREAMS: usize = 8;
/// Whole compressed spans a thread takes on in a large read before another thread is added.
const PAR_MIN_PER_THREAD: usize = 4;

thread_local! {
    /// A span's stored bytes, kept for the thread's next decode.
    static PAYLOAD: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

#[derive(Default)]
struct Shard {
    spans: HashMap<u32, (Arc<Vec<u8>>, u64)>,
    clock: u64,
    bytes: usize,
}

/// Reads that go through the spans in order, each by the span it used last.
#[derive(Default)]
struct Streams {
    /// (span used last, first span not asked for yet, when).
    list: [Option<(usize, usize, u64)>; STREAMS],
    clock: u64,
}

impl Streams {
    /// Span `i` is used: the spans to ask for, up to `READ_AHEAD` past it, when the one before it
    /// was used last by some stream. (Spans asked for already are not asked for again.)
    fn used(&mut self, i: usize) -> std::ops::Range<usize> {
        self.clock += 1;
        let now = self.clock;
        if let Some(s) = self.list.iter_mut().flatten().find(|s| s.0 == i) {
            s.2 = now;
            return 0..0;
        }
        if let Some(s) = self.list.iter_mut().flatten().find(|s| s.0 + 1 == i) {
            let (from, to) = (s.1.max(i + 1), i + 1 + READ_AHEAD);
            *s = (i, to, now);
            return from..to;
        }
        let oldest = self.list.iter_mut().min_by_key(|s| s.map_or(0, |s| s.2)).expect("streams");
        *oldest = Some((i, i + 1, now));
        0..0
    }
}

/// What one piece of a read is.
enum Piece {
    Zero,
    /// Raw stored bytes at this offset of the stored image.
    Raw(u64),
    Whole(usize),
    Part(usize, usize),
}

pub(crate) struct Mount {
    outer: OuterImage,
    image: OuterFile,
    spans: Vec<PackedSpan>,
    size: u64,
    superblock: u64,
    shards: Vec<Mutex<Shard>>,
    cache_bytes: AtomicUsize,
    threads: AtomicUsize,
    streams: Mutex<Streams>,
    ahead: Mutex<Option<Sender<u32>>>,
}

impl Mount {
    /// The inner image of `image` (`pfs_image.dat` in `outer`) as `layout` (the bytes of
    /// `naps_pkg_layout.dat`) describes it.
    pub fn new(outer: OuterImage, image: OuterFile, layout: &Layout) -> io::Result<Mount> {
        let size = layout.uncompressed_size();
        if size == 0 {
            return Err(bad("its layout describes an empty inner image"));
        }
        let mut spans = build_spans(layout)?;
        spans.shrink_to_fit();
        if spans.last().is_some_and(|s| s.end() > size) {
            return Err(bad("its layout has blocks past the end of the inner image"));
        }
        let candidates: Vec<u64> = layout.files.iter().rev().skip(1).take(7).map(|f| f.offset).collect();
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8);
        let mut m = Mount {
            outer,
            image,
            spans,
            size,
            superblock: 0,
            shards: (0..SHARDS).map(|_| Mutex::new(Shard::default())).collect(),
            cache_bytes: AtomicUsize::new(DEFAULT_CACHE_BYTES),
            threads: AtomicUsize::new(threads),
            streams: Mutex::new(Streams::default()),
            ahead: Mutex::new(None),
        };
        m.superblock = m.find_superblock(&candidates)?;
        Ok(m)
    }

    /// Size of the expanded image.
    pub fn size(&self) -> u64 {
        self.size
    }

    /// Offset of the inner PFS superblock.
    pub fn superblock(&self) -> u64 {
        self.superblock
    }

    pub fn outer_encrypted(&self) -> bool {
        self.outer.is_encrypted()
    }

    /// The filesystem metadata starts at the beginning of the last real file; a scan of 64 KiB
    /// boundaries from the end is the fallback.
    fn find_superblock(&self, candidates: &[u64]) -> io::Result<u64> {
        if let Some(&c) = candidates.iter().find(|&&c| self.has_superblock(c)) {
            return Ok(c);
        }
        let mut p = self.size.saturating_sub(0x10000) & !0xFFFF;
        loop {
            if self.has_superblock(p) {
                return Ok(p);
            }
            if p == 0 {
                break;
            }
            p -= 0x10000;
        }
        Err(bad("the inner image has no filesystem superblock"))
    }

    fn has_superblock(&self, at: u64) -> bool {
        let mut head = [0u8; 16];
        if at.checked_add(16).is_none_or(|e| e > self.size) {
            return false;
        }
        // (A span nothing points at may be unreadable; that just means "not here".)
        self.read(at, &mut head).is_ok() && le64(&head, 0) == PFS_VERSION && le64(&head, 8) == PFS_MAGIC
    }

    /// Index of the span holding `pos`, or Err(index of the next span) when it falls in a gap.
    fn find_span(&self, pos: u64) -> Result<usize, usize> {
        let i = self.spans.partition_point(|s| s.end() <= pos);
        match self.spans.get(i) {
            Some(s) if s.logical() <= pos => Ok(i),
            _ => Err(i),
        }
    }

    /// Fills `buf` from `pos` of the expanded image.
    ///
    /// Raw spans are read straight into `buf` (neighbours whose stored bytes follow one another
    /// with one read), parts of compressed spans come through the cache, and whole compressed
    /// spans are decoded straight into `buf`, on several threads when a read covers many.
    pub fn read(&self, pos: u64, buf: &mut [u8]) -> io::Result<()> {
        if pos.checked_add(buf.len() as u64).is_none_or(|e| e > self.size) {
            return Err(bad("a read goes past the end of the inner image"));
        }
        let mut jobs: Vec<(usize, &mut [u8])> = Vec::new();
        let mut rest: &mut [u8] = buf;
        let mut p = pos;
        while !rest.is_empty() {
            let left = rest.len();
            let (take, action) = match self.find_span(p) {
                Err(next) => {
                    // Before the first span or in a gap: zeros up to the next span (or the end).
                    let limit = self.spans.get(next).map_or(self.size, |s| s.logical());
                    (((limit - p) as usize).min(left), Piece::Zero)
                }
                Ok(i) => {
                    let s = self.spans[i].get();
                    let inside = (p - s.logical) as usize;
                    let take = (s.length as usize - inside).min(left);
                    let plain = s.kde == 0 && s.shuffle == 0;
                    if plain && is_deduplicated_zero(&s) {
                        (take, Piece::Zero)
                    } else if plain && s.stored_length == s.length {
                        // (Raw: this span and the raw ones whose stored bytes follow, one read.)
                        let mut take = take;
                        let mut j = i;
                        while take < left {
                            let (a, b) = (self.spans[j].get(), match self.spans.get(j + 1) { Some(b) => b.get(), None => break });
                            let raw = b.kde == 0 && b.shuffle == 0 && b.stored_length == b.length && !is_deduplicated_zero(&b);
                            if !raw || b.logical != a.logical + a.length as u64 || b.stored != a.stored + a.stored_length as u64 {
                                break;
                            }
                            take = (take + b.length as usize).min(left);
                            j += 1;
                        }
                        (take, Piece::Raw(s.stored + inside as u64))
                    } else if inside == 0 && take == s.length as usize {
                        (take, Piece::Whole(i))
                    } else {
                        (take, Piece::Part(i, inside))
                    }
                }
            };
            let (head, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            p += take as u64;
            match action {
                Piece::Zero => head.fill(0),
                Piece::Raw(at) => {
                    if at.checked_add(take as u64).is_none_or(|e| e > self.image.size) {
                        return Err(bad("a layout block lies outside the inner image"));
                    }
                    self.image.read(&self.outer, at, head)?;
                }
                Piece::Whole(i) => jobs.push((i, head)),
                Piece::Part(i, inside) => {
                    let d = self.cached(i)?;
                    head.copy_from_slice(&d[inside..inside + take]);
                }
            }
        }
        self.decode_all(jobs)
    }

    /// Whole spans decoded into their places, shared out over threads when there are several.
    fn decode_all(&self, mut jobs: Vec<(usize, &mut [u8])>) -> io::Result<()> {
        let threads = self.threads.load(Ordering::Relaxed).min(jobs.len().div_ceil(PAR_MIN_PER_THREAD));
        if threads <= 1 {
            for (i, out) in jobs {
                self.decode_whole(i, out)?;
            }
            return Ok(());
        }
        let per = jobs.len().div_ceil(threads);
        std::thread::scope(|sc| {
            let mut parts = jobs.chunks_mut(per);
            let first = parts.next();
            let handles: Vec<_> = parts
                .map(|part| {
                    sc.spawn(move || -> io::Result<()> {
                        for (i, out) in part.iter_mut() {
                            self.decode_whole(*i, out)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            let mut r = Ok(());
            if let Some(part) = first {
                for (i, out) in part.iter_mut() {
                    if let Err(e) = self.decode_whole(*i, out) {
                        r = Err(e);
                        break;
                    }
                }
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => r = r.and(Err(e)),
                    Err(_) => r = r.and(Err(io::Error::other("a decompressing thread failed"))),
                }
            }
            r
        })
    }

    /// A whole span into `out`: copied from the cache when it is there, else decoded.
    fn decode_whole(&self, i: usize, out: &mut [u8]) -> io::Result<()> {
        if let Some(d) = self.cache_get(i) {
            out.copy_from_slice(&d);
            return Ok(());
        }
        self.decode(i, out)
    }

    fn shard(&self, i: usize) -> &Mutex<Shard> {
        &self.shards[i % SHARDS]
    }

    fn cache_get(&self, i: usize) -> Option<Arc<Vec<u8>>> {
        let mut c = self.shard(i).lock().unwrap_or_else(|e| e.into_inner());
        c.clock += 1;
        let t = c.clock;
        c.spans.get_mut(&(i as u32)).map(|e| {
            e.1 = t;
            e.0.clone()
        })
    }

    fn cache_put(&self, i: usize, v: Arc<Vec<u8>>) {
        let limit = self.cache_bytes.load(Ordering::Relaxed) / SHARDS;
        if v.len() > limit {
            return;
        }
        let mut c = self.shard(i).lock().unwrap_or_else(|e| e.into_inner());
        if let Some(old) = c.spans.insert(i as u32, (v.clone(), 0)) {
            c.bytes -= old.0.len();
        }
        c.bytes += v.len();
        while c.bytes > limit {
            let Some(old) = c.spans.iter().min_by_key(|(_, (_, t))| *t).map(|(k, _)| *k) else { break };
            if let Some(o) = c.spans.remove(&old) {
                c.bytes -= o.0.len();
            }
        }
        c.clock += 1;
        let t = c.clock;
        if let Some(e) = c.spans.get_mut(&(i as u32)) {
            e.1 = t;
        }
    }

    /// Span `i` through the cache. A use right after one of the span before it reads as a file
    /// read in order: the next spans are decoded ahead on the read-ahead thread.
    fn cached(&self, i: usize) -> io::Result<Arc<Vec<u8>>> {
        let next = self.streams.lock().unwrap_or_else(|e| e.into_inner()).used(i);
        if !next.is_empty() {
            self.read_ahead(next);
        }
        if let Some(d) = self.cache_get(i) {
            return Ok(d);
        }
        let mut v = vec![0u8; self.spans[i].get().length as usize];
        self.decode(i, &mut v)?;
        let v = Arc::new(v);
        self.cache_put(i, v.clone());
        Ok(v)
    }

    /// Asks the read-ahead thread for the compressed ones of `spans`.
    fn read_ahead(&self, spans: std::ops::Range<usize>) {
        let tx = self.ahead.lock().unwrap_or_else(|e| e.into_inner());
        let Some(tx) = tx.as_ref() else { return };
        for j in spans.start..spans.end.min(self.spans.len()) {
            let s = self.spans[j].get();
            if s.stored_length != s.length && !is_deduplicated_zero(&s) {
                let _ = tx.send(j as u32);
            }
        }
    }

    /// Starts the read-ahead thread (it ends when the mount is dropped).
    pub fn start_read_ahead(self: &Arc<Self>) {
        let (tx, rx) = std::sync::mpsc::channel::<u32>();
        let weak = Arc::downgrade(self);
        let spawned = std::thread::Builder::new().name("ps5pkg-read-ahead".into()).spawn(move || {
            while let Ok(i) = rx.recv() {
                let Some(m) = weak.upgrade() else { break };
                let i = i as usize;
                if i >= m.spans.len() || m.cache_get(i).is_some() {
                    continue;
                }
                let mut v = vec![0u8; m.spans[i].get().length as usize];
                if m.decode(i, &mut v).is_ok() {
                    m.cache_put(i, Arc::new(v));
                }
            }
        });
        if spawned.is_ok() {
            *self.ahead.lock().unwrap_or_else(|e| e.into_inner()) = Some(tx);
        }
    }

    /// The decoded-block cache's size in bytes.
    pub fn set_cache_bytes(&self, n: usize) {
        self.cache_bytes.store(n, Ordering::Relaxed);
        // (Shards over the new size shrink at their next insert; a size of 0 empties them now.)
        if n / SHARDS == 0 {
            for sh in &self.shards {
                let mut c = sh.lock().unwrap_or_else(|e| e.into_inner());
                c.spans.clear();
                c.bytes = 0;
            }
        }
    }

    /// Threads that decode one large read's blocks (1: the reading thread alone).
    pub fn set_threads(&self, n: usize) {
        self.threads.store(n.clamp(1, 64), Ordering::Relaxed);
    }

    /// Span `i` decoded into `out` (its length).
    fn decode(&self, i: usize, out: &mut [u8]) -> io::Result<()> {
        let s = self.spans[i].get();
        debug_assert_eq!(out.len(), s.length as usize);
        if s.kde != 0 {
            return Err(unsupported(format!("layout block {i} needs predictor mode {}, which is not supported", s.kde)));
        }
        if s.shuffle != 0 {
            return Err(unsupported(format!("layout block {i} uses a byte shuffle, which is not supported")));
        }
        // A deduplicated all-zero block stores only a stub; the expanded bytes are zeros.
        if is_deduplicated_zero(&s) {
            out.fill(0);
            return Ok(());
        }
        if s.stored.checked_add(s.stored_length as u64).is_none_or(|e| e > self.image.size) {
            return Err(bad(format!(
                "layout block {i} lies outside the inner image (offset 0x{:X}, {} bytes)",
                s.stored, s.stored_length
            )));
        }
        if s.stored_length == s.length {
            return self.image.read(&self.outer, s.stored, out);
        }
        PAYLOAD.with(|p| {
            let mut p = p.borrow_mut();
            p.resize(s.stored_length as usize, 0);
            self.image.read(&self.outer, s.stored, &mut p[..])?;
            let first = if s.length > CHUNK_128K { s.even_length as usize } else { 0 };
            kraken::decode_block(&p[..], flags_of(&s), first, out)
                .map_err(|e| bad(format!("layout block {i} could not be decompressed ({e})")))
        })
    }
}

/// The block's Kraken flags byte from its even/odd bits: per 128 KiB half, 0x02/0x20 newLZ and
/// 0x01/0x10 the sub (delta) literal model.
fn flags_of(s: &Span) -> u8 {
    (if s.even & 4 != 0 { 2 } else { 0 })
        | (if s.even & 2 != 0 { 1 } else { 0 })
        | (if s.odd & 4 != 0 { 0x20 } else { 0 })
        | (if s.odd & 2 != 0 { 0x10 } else { 0 })
}

fn is_deduplicated_zero(s: &Span) -> bool {
    let odd16 = s.odd == 1 && s.stored_length == 16 && s.length > 16;
    let even8 = s.odd == 0 && s.stored_length == 8 && s.length > 8 && s.length <= CHUNK_128K;
    (odd16 || even8) && s.even_length == 8 && s.even == 1 && s.kde == 0 && s.shuffle == 0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(even: u8, odd: u8, stored_length: u32, length: u32, even_length: u32) -> Span {
        Span { logical: 0, stored: 0, length, stored_length, even_length, even, odd, shuffle: 0, kde: 0 }
    }

    /// A file read in order has every span after its second asked for once, ahead of its use,
    /// also while another file is read; reads here and there ask for nothing.
    #[test]
    fn files_read_in_order_are_read_ahead() {
        let mut s = Streams::default();
        let mut asked = Vec::new();
        for k in 0..20 {
            for (base, step) in [(100, 1), (500, 1), (1000, 7)] {
                let r = s.used(base + k * step);
                assert!(s.used(base + k * step).is_empty());
                assert!(r.is_empty() || r.start > base + k * step && base < 1000);
                asked.extend(r);
            }
        }
        asked.sort();
        assert_eq!(asked, (102..122).chain(502..522).collect::<Vec<_>>());
    }

    #[test]
    fn flags_and_zero_stubs() {
        assert_eq!(flags_of(&span(6, 4, 0, 0, 0)), 0x23);
        assert_eq!(flags_of(&span(4, 6, 0, 0, 0)), 0x32);
        assert!(is_deduplicated_zero(&span(1, 1, 16, 0x40000, 8)));
        assert!(is_deduplicated_zero(&span(1, 0, 8, 0x20000, 8)));
        assert!(!is_deduplicated_zero(&span(1, 0, 8, 0x20001, 8)));
        assert!(!is_deduplicated_zero(&span(6, 4, 16, 0x40000, 8)));
    }
}
