//! Opt-in input retention for interpreter checks of one captured frame.
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("DS_EMU_REPLAY_INPUTS").ok().as_deref() == Some("1"))
}

const MAX_BYTES: usize = 64 << 20;
const MAX_RANGES: usize = 1 << 20;

#[derive(Default)]
struct Reads {
    ranges: BTreeMap<(u64, usize), Vec<u8>>,
    bytes: usize,
    changed: u64,
    omitted: u64,
    unmapped: Vec<(u64, usize)>,
}

impl Reads {
    fn observe(&mut self, addr: u64, bytes: &[u8]) {
        let key = (addr, bytes.len());
        if let Some(before) = self.ranges.get(&key) {
            if before != bytes { self.changed += 1; }
            return;
        }
        if bytes.len() > MAX_BYTES.saturating_sub(self.bytes) || self.ranges.len() >= MAX_RANGES {
            self.omitted += 1;
            return;
        }
        self.bytes += bytes.len();
        self.ranges.insert(key, bytes.to_vec());
    }
}

pub(super) struct Record {
    dir: PathBuf,
    reads: Reads,
    images: BTreeMap<u64, [u32; 8]>,
}

impl Record {
    pub(super) fn new(addr: u64) -> Option<Self> {
        if !enabled() || !super::super::capture::capturing() { return None; }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = crate::run_dir()?.join("replay").join(format!("{seq:04}-{addr:x}"));
        std::fs::create_dir_all(&dir).ok()?;
        Some(Self { dir, reads: Reads::default(), images: BTreeMap::new() })
    }

    fn save(&self, name: &str, bytes: &[u8]) -> bool {
        match std::fs::write(self.dir.join(name), bytes) {
            Ok(()) => true,
            Err(e) => { crate::warn!("emu replay: failed to save {name}: {e}"); false }
        }
    }

    /// Retain complete direct bindings as well as the pointer targets the interpreter
    /// reaches. This keeps header/view/argument records even when a branch skips them.
    pub(super) fn bound_buffers(&mut self, p: &super::super::shaders::Prepared) {
        for r in &p.resources {
            let super::super::shaders::Resolved::Buffer(v) = r else { continue };
            let Some(n) = v.byte_size().filter(|&n| n > 0) else { continue };
            if n > MAX_BYTES as u64 || !super::super::cp::guest_readable(v.base, n) {
                self.reads.omitted += 1;
                continue;
            }
            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(v.base) as *const u8, n as usize) };
            self.observe(v.base, bytes);
        }
    }

    pub(super) fn observe(&mut self, addr: u64, bytes: &[u8]) { self.reads.observe(addr, bytes); }

    pub(super) fn image(&mut self, raw: &[u32; 8]) {
        self.images.entry(super::super::desc::Tsharp::decode(raw).base).or_insert(*raw);
    }

    pub(super) fn unmapped(&mut self, addr: u64, len: usize) {
        if self.reads.unmapped.len() < 128 { self.reads.unmapped.push((addr, len)); }
    }

    pub(super) fn before(&self, env: &super::Env, launch: &rdna::emu::Launch, groups: [u32; 3], errors: &[String], sampled: u64, total: u64) {
        // A read log, including pointer targets reached by scalar/global loads. Repeated
        // reads that changed are explicitly incomplete evidence, never silently replaced.
        let mut data = Vec::with_capacity(self.reads.bytes + self.reads.ranges.len() * 16);
        for (&(addr, len), bytes) in &self.reads.ranges {
            data.extend_from_slice(&addr.to_le_bytes());
            data.extend_from_slice(&(len as u64).to_le_bytes());
            data.extend_from_slice(bytes);
        }
        let mut io_ok = self.save("reads-before.bin", &data);
        for (&(base, mip), image) in &env.images {
            let Some(image) = image else { continue };
            io_ok &= self.save(&format!("image-{base:x}-m{mip}-{}x{}x{}.bin", image.width, image.height, image.texel), &image.data);
        }
        let meta = serde_json::json!({
            "format": 1, "input_files_written": io_ok, "probe": launch.probe, "ranges": "u64 address, u64 byte length, bytes; little endian",
            "shader": launch.code_base, "user": launch.user, "rsrc2": launch.rsrc2,
            "wave64": launch.wave64, "local_size": launch.local_size, "threads": launch.threads,
            "lds_bytes": launch.lds_bytes, "float_mode": launch.float_mode,
            "groups": groups, "sampled_groups": sampled, "total_groups": total,
            "all_groups_checked": sampled == total && errors.is_empty() && self.reads.omitted == 0 && self.reads.changed == 0 && env.unmapped == 0 && env.missing_images == 0,
            "stability": "exact address/length repeats checked; overlapping ranges may represent different times",
            "image_descriptors": self.images.iter().map(|(base, raw)| (format!("{base:x}"), raw)).collect::<BTreeMap<_, _>>(),
            "changed_reads": self.reads.changed, "omitted_reads": self.reads.omitted,
            "unmapped_reads": env.unmapped, "unmapped_examples": self.reads.unmapped,
            "missing_images": env.missing_images, "errors": errors,
            "read_bytes": self.reads.bytes, "time_ms": crate::log::elapsed_ms(),
        });
        if let Ok(bytes) = serde_json::to_vec_pretty(&meta) { self.save("launch.json", &bytes); }
        crate::info!("emu replay: {} bytes in {} read ranges -> {}", self.reads.bytes, self.reads.ranges.len(), self.dir.display());
    }

    pub(super) fn after(&self, env: &super::Env) {
        let mut after = Vec::with_capacity(self.reads.bytes + self.reads.ranges.len() * 16);
        for &(addr, len) in self.reads.ranges.keys() {
            if !super::super::cp::guest_readable(addr, len as u64) { continue; }
            let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(addr) as *const u8, len) };
            after.extend_from_slice(&addr.to_le_bytes()); after.extend_from_slice(&(len as u64).to_le_bytes()); after.extend_from_slice(bytes);
        }
        self.save("reads-after.bin", &after);
        for (&(base, mip), image) in &env.images {
            if image.is_none() { continue; }
            let Some(raw) = self.images.get(&base) else { continue };
            let ts = super::super::desc::Tsharp::decode(raw);
            if let Ok((data, w, h, texel)) = super::super::images::with(|im| im.snapshot_raw_level(&ts, mip)) {
                self.save(&format!("image-after-{base:x}-m{mip}-{w}x{h}x{texel}.bin"), &data);
            }
        }
        // All interpreter-written ranges are retained even when CPU and GPU agree.
        let (mut cpu, mut gpu) = (Vec::new(), Vec::new());
        let mut it = env.writes.iter().peekable();
        while let Some((&start, _)) = it.peek().map(|(a, b)| (*a, *b)) {
            let mut seg = Vec::new();
            while let Some((&addr, &value)) = it.peek().map(|(a, b)| (*a, *b)) {
                if addr != start + seg.len() as u64 { break; }
                seg.push(value); it.next();
            }
            cpu.extend_from_slice(&start.to_le_bytes()); cpu.extend_from_slice(&(seg.len() as u64).to_le_bytes()); cpu.extend_from_slice(&seg);
            if super::super::cp::guest_readable(start, seg.len() as u64) {
                let bytes = unsafe { std::slice::from_raw_parts(::platform::guestspace::host(start) as *const u8, seg.len()) };
                gpu.extend_from_slice(&start.to_le_bytes()); gpu.extend_from_slice(&(bytes.len() as u64).to_le_bytes()); gpu.extend_from_slice(bytes);
            }
        }
        self.save("writes-cpu.bin", &cpu);
        self.save("writes-gpu.bin", &gpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repeated_reads_retain_the_first_input_and_report_change() {
        let mut r = Reads::default();
        r.observe(0x100, &[1, 2]); r.observe(0x100, &[1, 2]); r.observe(0x100, &[3, 4]);
        assert_eq!(r.ranges[&(0x100, 2)], [1, 2]); assert_eq!(r.bytes, 2); assert_eq!(r.changed, 1);
    }
    #[test]
    fn a_read_over_the_budget_marks_the_record_incomplete() {
        let mut r = Reads::default(); r.bytes = MAX_BYTES - 1;
        r.observe(0x100, &[1, 2]);
        assert_eq!(r.omitted, 1); assert!(r.ranges.is_empty());
    }
}
