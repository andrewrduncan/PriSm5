//! Diagnosis (`drawlook`): a table of guest memory as the card holds it AT the first draw of a frame
//! that reads it, copied in the draw's own command buffer, and once more after that frame's last draw;
//! beside it the same bytes as the CPU reads them while the draw is recorded and once its batch has
//! ended. Titles keep several copies of such a table and fill one while the card reads another: a line
//! of each copy every 16 KiB, taken at the recording too, shows which one is being filled.
//!
//! A draw reads the table when two of its vertex stage's user registers hold an address in one of the
//! copies. Off unless called; while it runs, each look ends the render pass and adds barriers.

use super::hal;
use parking_lot::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

/// The tables looked for: `count` of `bytes` each, `stride` apart from `base` on (whole pages).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tables {
    pub base: u64,
    pub bytes: u64,
    pub stride: u64,
    pub count: u64,
}

impl Tables {
    /// The copy address `a` lies in.
    fn of(&self, a: u64) -> Option<u64> {
        let k = a.checked_sub(self.base)? / self.stride;
        (k < self.count && a - self.base - k * self.stride < self.bytes).then_some(k)
    }

    /// The copy an address in two neighbouring registers lies in (a buffer descriptor's first two
    /// words: the address's upper 16 bits, the stride above them).
    pub fn read_by(&self, user: &[u32]) -> Option<u64> {
        user.windows(2).find_map(|w| self.of(w[0] as u64 | ((w[1] & 0xffff) as u64) << 32))
    }
}

#[cfg(test)]
#[test]
fn a_draw_names_the_copy_it_reads_in_two_registers() {
    let t = Tables { base: 0x804_b220_0000, bytes: 0x3d_0000, stride: 0x5d_0000, count: 4 };
    assert_eq!(t.read_by(&[7, 0xb220_0080, 0x0030_0804, 1]), Some(0));
    assert_eq!(t.read_by(&[0xb337_0080, 0x0030_0804]), Some(3), "the last copy");
    assert_eq!(t.read_by(&[0xb25d_0000, 0x0030_0804]), None, "between two copies");
    assert_eq!(t.read_by(&[0xb394_0080, 0x0030_0804]), None, "past the last");
    assert_eq!(t.read_by(&[0x0030_0804, 0xb220_0080]), None);
}

/// One copy by the card: when, of which table, into which host memory, how much of it lay in a window.
struct Shot {
    name: String,
    buf: hal::Buffer,
    mem: hal::Memory,
    ptr: usize,
    /// The CPU's view at the recording and after the batch.
    cpu: [Vec<u8>; 2],
    line: String,
}

struct Look {
    t: Tables,
    left: u32,
    n: u32,
    /// Flip and copy of the last first draw: its second look is still to come.
    open: Option<(u64, u64)>,
    lines: Vec<u8>,
}

static ON: AtomicBool = AtomicBool::new(false);
static LOOK: Mutex<Option<Look>> = Mutex::new(None);
static DONE: Mutex<Vec<Shot>> = Mutex::new(Vec::new());
/// Shots recorded and not yet in `DONE`.
static OUT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Counts a shot out until its batch ended or was thrown away; the last one has the files written.
struct Out;

impl Drop for Out {
    fn drop(&mut self) {
        if OUT.fetch_sub(1, Ordering::AcqRel) == 1 && !on() {
            let _ = std::thread::Builder::new().name("drawlook".into()).spawn(finish);
        }
    }
}

pub fn start(t: Tables, frames: u32) -> Result<(), String> {
    let page = |v: u64| v % 0x1000 == 0;
    if t.base == 0 || t.bytes == 0 || t.count == 0 || !page(t.base) || !page(t.bytes) || !page(t.stride) || t.stride < t.bytes || t.count > 8 || t.bytes > 8 << 20 {
        return Err("whole pages, a stride no less than the size, up to 8 copies of 8 MiB".into());
    }
    if ON.load(Ordering::Acquire) || OUT.load(Ordering::Acquire) != 0 || !DONE.lock().is_empty() {
        return Err("one is still running".into());
    }
    *LOOK.lock() = Some(Look { t, left: frames.clamp(1, 24), n: 0, open: None, lines: Vec::new() });
    ON.store(true, Ordering::Release);
    Ok(())
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// What a draw with these user registers is to copy first: (name, guest address, bytes), at most
/// the table of the frame before (its second look) and its own (the first).
pub fn wants(user: &[u32], flip: u64) -> Vec<(String, u64, u64)> {
    let mut g = LOOK.lock();
    let Some(l) = g.as_mut() else { return Vec::new() };
    let Some(k) = l.t.read_by(user) else { return Vec::new() };
    // (A frame reads its own copy and the last frame's: a new frame is the first draw that reads the
    // copy after the one it was, whatever the flip counter says while the CPU is ahead.)
    if l.open.is_some_and(|(_, was)| k != (was + 1) % l.t.count) {
        return Vec::new();
    }
    let at = |k: u64| l.t.base + k * l.t.stride;
    let mut v = Vec::new();
    if let Some((f, was)) = l.open.take() {
        v.push((format!("{:02}-last-{f}-{was}", l.n - 1), at(was), l.t.bytes));
    }
    if l.left > 0 {
        l.left -= 1;
        v.push((format!("{:02}-first-{flip}-{k}", l.n), at(k), l.t.bytes));
        l.open = Some((flip, k));
        l.n += 1;
        // A line of every copy every 16 KiB: which one is being filled now.
        for c in 0..l.t.count {
            let mut o = 0;
            while o < l.t.bytes {
                l.lines.extend_from_slice(&guest(at(c) + o + 0x100, 64));
                o += 0x4000;
            }
        }
    } else {
        ON.store(false, Ordering::Release);
    }
    v
}

/// `n` bytes of guest memory at `a`, page by page; zeros where nothing can be read.
fn guest(a: u64, n: u64) -> Vec<u8> {
    let mut v = vec![0u8; n as usize];
    let mut o = 0;
    while o < n {
        let m = (0x1000 - (a + o) % 0x1000).min(n - o);
        let p = &mut v[o as usize..(o + m) as usize];
        #[cfg(unix)]
        let ok = unsafe { crate::platform::sys::read_memory(a + o, p.as_mut_ptr() as _, p.len()) } == p.len() as isize;
        #[cfg(not(unix))]
        let ok = super::cp::guest_readable(a + o, m) && {
            unsafe { std::ptr::copy_nonoverlapping((a + o) as *const u8, p.as_mut_ptr(), p.len()) };
            true
        };
        if !ok {
            p.fill(0);
        }
        o += m;
    }
    v
}

/// Records the copy of guest [a, a + n) through the import windows alive (outside a render pass),
/// between barriers; what to do once the batch has ended.
pub fn record(cmd: hal::CmdBuffer, name: String, a: u64, n: u64) -> Option<Box<dyn FnOnce() + Send>> {
    let (buf, mem, ptr) = hal::host_buffer(n, hal::BufUsage::TRANSFER_DST).ok()?;
    // SAFETY: `n` bytes of host-visible memory no command uses yet.
    unsafe { std::ptr::write_bytes(ptr, 0, n as usize) };
    let c = hal::Cmd::raw(cmd);
    let before = hal::MemoryBarrier::new(hal::Access::MEMORY_WRITE, hal::Access::MEMORY_READ);
    c.barrier(hal::Stages::ALL, hal::Stages::ALL, &[before], &[]);
    let (mut o, mut seen, mut windows) = (0u64, 0u64, 0u32);
    while o < n {
        match super::exec::window_buffer_of(a + o) {
            Some((s, e, _, b, _)) => {
                let m = (e - (a + o)).min(n - o);
                c.copy_buffer(b, buf, &[hal::BufferCopy { src_offset: a + o - s, dst_offset: o, size: m }]);
                (o, seen, windows) = (o + m, seen + m, windows + 1);
            }
            None => o += 0x1000,
        }
    }
    let after = hal::MemoryBarrier::new(hal::Access::TRANSFER_WRITE, hal::Access::HOST_READ);
    c.barrier(hal::Stages::ALL, hal::Stages::ALL, &[after], &[]);
    let t0 = std::time::Instant::now();
    let now = guest(a, n);
    let mut line = format!("{name}: {a:#x}+{n:#x}, {:#x} bytes in {windows} windows", seen);
    let ptr = ptr as usize;
    OUT.fetch_add(1, Ordering::AcqRel);
    let out = Out;
    Some(Box::new(move || {
        let _out = out;
        let then = guest(a, n);
        line += &format!(", batch ended {} us after the recording", t0.elapsed().as_micros());
        DONE.lock().push(Shot { name, buf, mem, ptr, cpu: [now, then], line });
    }))
}

/// Writes the shots into the run directory: look-<name>-{card,cpu1,cpu2}.bin, look-lines.bin.
fn finish() {
    let shots = std::mem::take(&mut *DONE.lock());
    let look = LOOK.lock().take();
    let Some(dir) = crate::run_dir() else { return };
    for s in &shots {
        crate::info!("control: drawlook {}", s.line);
        // SAFETY: the copy has ended (its batch's action put it here) and the buffer lives until below.
        let card = unsafe { std::slice::from_raw_parts(s.ptr as *const u8, s.cpu[0].len()) };
        for (k, v) in [("card", card), ("cpu1", &s.cpu[0][..]), ("cpu2", &s.cpu[1][..])] {
            if let Err(e) = std::fs::write(dir.join(format!("look-{}-{k}.bin", s.name)), v) {
                crate::warn!("control: drawlook {}: {e}", s.name);
            }
        }
        hal::free_buffer(s.buf, s.mem);
    }
    if let Some(l) = look {
        let _ = std::fs::write(dir.join("look-lines.bin"), &l.lines);
    }
    crate::info!("control: drawlook done, {} shots", shots.len());
}
