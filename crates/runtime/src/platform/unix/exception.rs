/// This program's own code: [start, end) of its file's mappings (the load base by `dladdr` of a
/// function of it, the end from `/proc/self/maps` on Linux). (0, 0) where it can't be told. Until
/// 2026-12-23 always (0, 0): every fault of our own code counted as 'other code' (front end 4's
/// releases, the arming census) and was named by a bare address no one could resolve.
pub fn host_image() -> (u64, u64) {
    *IMAGE.get_or_init(|| {
        let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
        if unsafe { libc::dladdr(host_image as *const libc::c_void, &mut info) } == 0 || info.dli_fname.is_null() {
            return (0, 0);
        }
        let base = info.dli_fbase as u64;
        let file = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().into_owned();
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap_or_default();
        image_end(&maps, base, &file).map_or((0, 0), |end| (base, end))
    })
}

static IMAGE: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();

/// `host_image` if it was found already, else (0, 0): for signal handlers, which may not look.
pub fn host_image_known() -> (u64, u64) {
    IMAGE.get().copied().unwrap_or((0, 0))
}

/// The end of the mappings of `file` from `base` on, in a `/proc/self/maps` text (the program's
/// path there may be the full one where `dladdr` gave the one it was started by).
fn image_end(maps: &str, base: u64, file: &str) -> Option<u64> {
    let name = file.rsplit('/').next().unwrap_or(file);
    maps.lines()
        .filter_map(|l| {
            let mut f = l.split_whitespace();
            let range = f.next()?;
            let path = f.nth(4)?;
            let (a, b) = range.split_once('-')?;
            let (a, b) = (u64::from_str_radix(a, 16).ok()?, u64::from_str_radix(b, 16).ok()?);
            (a >= base && path.rsplit('/').next() == Some(name)).then_some(b)
        })
        .max()
}

#[cfg(test)]
#[test]
fn the_programs_own_code_is_its_image() {
    let maps = "55d0aa000000-55d0aa100000 r--p 00000000 08:02 1234 /data/bins/prism5-vk-x\n55d0aa100000-55d0ab000000 r-xp 00100000 08:02 1234 /data/bins/prism5-vk-x\n55d0ab000000-55d0ab100000 rw-p 00000000 00:00 0 \n7f0000000000-7f0000100000 r-xp 00000000 08:02 99 /usr/lib/libc.so.6\n";
    assert_eq!(image_end(maps, 0x55d0_aa00_0000, "./prism5-vk-x"), Some(0x55d0_ab00_0000));
    assert_eq!(image_end(maps, 0x55d0_aa00_0000, "other"), None);
    let (b, e) = host_image();
    let here = the_programs_own_code_is_its_image as usize as u64;
    assert!(b != 0 || !cfg!(target_os = "linux"), "found on Linux");
    if b != 0 {
        assert!((b..e).contains(&here), "{b:#x}..{e:#x} holds {here:#x}");
        let name = host_symbol(here);
        assert!(name.contains("the_programs_own_code_is_its_image+0x0") || name == format!("prism5+{:#x}", here - b), "{name}");
    }
}

pub fn describe_guest(addr: u64) -> String {
    crate::loader::describe_addr(addr)
}
/// A sampled frame's function: in this program its name (from the program's own symbol table);
/// in a guest module the guest's description; elsewhere the library and its symbol.
pub fn frame_label(addr: u64) -> String {
    let (b, e) = host_image();
    if (b..e).contains(&addr) {
        return match image_symbol(addr) {
            Some((name, _)) => name.to_string(),
            None => "prism5".into(),
        };
    }
    if crate::loader::module_at(addr).is_some() {
        return describe_guest(addr);
    }
    host_symbol(addr).split("+0x").next().unwrap_or("?").to_string()
}

/// This program's functions from its own symbol table (`/proc/self/exe`'s `.symtab`; its own
/// functions are not exported, so `dladdr` cannot name them): (start, end, demangled name),
/// sorted, at their loaded addresses. Empty where the file has none (stripped) or can't be read.
fn image_symbols() -> &'static [(u64, u64, String)] {
    static SYMS: std::sync::OnceLock<Vec<(u64, u64, String)>> = std::sync::OnceLock::new();
    SYMS.get_or_init(|| {
        let (base, _) = host_image();
        if base == 0 {
            return Vec::new();
        }
        let Ok(f) = std::fs::File::open("/proc/self/exe") else { return Vec::new() };
        read_symbols(&f, base).unwrap_or_default()
    })
}

/// `image_symbols` from an ELF64 file loaded at `base` (its first loadable segment's place).
fn read_symbols(f: &std::fs::File, base: u64) -> Option<Vec<(u64, u64, String)>> {
    use std::os::unix::fs::FileExt;
    let read = |off: u64, len: usize| -> Option<Vec<u8>> {
        let mut v = vec![0u8; len];
        f.read_exact_at(&mut v, off).ok()?;
        Some(v)
    };
    let u16_ = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]) as u64;
    let u32_ = |b: &[u8], o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64;
    let u64_ = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    let h = read(0, 64)?;
    if &h[..4] != b"\x7fELF" || h[4] != 2 || h[5] != 1 {
        return None;
    }
    let (phoff, phsz, phnum) = (u64_(&h, 0x20), u16_(&h, 0x36), u16_(&h, 0x38));
    let (shoff, shsz, shnum) = (u64_(&h, 0x28), u16_(&h, 0x3a), u16_(&h, 0x3c));
    let ph = read(phoff, (phsz * phnum) as usize)?;
    let first = (0..phnum as usize).filter(|&i| u32_(&ph, i * phsz as usize) == 1).map(|i| u64_(&ph, i * phsz as usize + 0x10)).min()?;
    let bias = base.wrapping_sub(first & !0xfff);
    let sh = read(shoff, (shsz * shnum) as usize)?;
    let sec = |i: usize| {
        let o = i * shsz as usize;
        (u32_(&sh, o + 4), u64_(&sh, o + 0x18), u64_(&sh, o + 0x20), u32_(&sh, o + 0x28) as usize)
    };
    let sym = (0..shnum as usize).find(|&i| sec(i).0 == 2)?;
    let (_, so, ss, link) = sec(sym);
    let (_, to, ts, _) = sec(link);
    let (syms, strs) = (read(so, ss as usize)?, read(to, ts as usize)?);
    let mut out: Vec<(u64, u64, String)> = syms
        .chunks_exact(24)
        .filter(|e| e[4] & 0xf == 2 && u64_(e, 8) != 0)
        .filter_map(|e| {
            let name = strs.get(u32_(e, 0) as usize..)?;
            let name = std::str::from_utf8(&name[..name.iter().position(|&c| c == 0)?]).ok()?;
            let start = bias.wrapping_add(u64_(e, 8));
            Some((start, start + u64_(e, 16).max(1), demangle(name)))
        })
        .collect();
    out.sort_unstable_by_key(|x| x.0);
    Some(out)
}

/// A mangled Rust name as a path: the v0 scheme (`_R..`, `V0::path`) or the legacy one (`_ZN..E`,
/// without its hash); others, and any this cannot read, as they are.
fn demangle(name: &str) -> String {
    if let Some(v0) = name.strip_prefix("_R") {
        // (A suffix the linker added, `.llvm.<n>`, left out.)
        let v0 = v0.split('.').next().unwrap_or(v0);
        let mut d = V0 { s: v0.as_bytes(), at: 0, depth: 0 };
        // (An encoding version number first, if any.)
        while d.peek().is_some_and(|c| c.is_ascii_digit()) {
            d.at += 1;
        }
        return d.path().unwrap_or_else(|| name.to_string());
    }
    let Some(mut rest) = name.strip_prefix("_ZN") else { return name.to_string() };
    let mut parts: Vec<String> = Vec::new();
    while !rest.starts_with('E') {
        let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
        let Ok(n) = rest[..digits].parse::<usize>() else { return name.to_string() };
        if digits == 0 || rest.len() < digits + n {
            return name.to_string();
        }
        parts.push(rest[digits..digits + n].to_string());
        rest = &rest[digits + n..];
    }
    if parts.last().is_some_and(|h| h.len() == 17 && h.starts_with('h') && h[1..].bytes().all(|c| c.is_ascii_hexdigit())) {
        parts.pop();
    }
    let mut out = parts.join("::");
    for (from, to) in [("$LT$", "<"), ("$GT$", ">"), ("$RF$", "&"), ("$BP$", "*"), ("$C$", ","), ("$SP$", "@"), ("$u20$", " "), ("$u27$", "'"), ("$u5b$", "["), ("$u5d$", "]"), ("$u7b$", "{"), ("$u7d$", "}"), ("$u7e$", "~"), ("..", "::")] {
        out = out.replace(from, to);
    }
    out.strip_prefix("_$").map(|s| format!("${s}")).unwrap_or(out)
}

/// A v0 symbol's reader (`demangle`): paths, impls, generic arguments, back references and the
/// common types; None where it meets what it does not know.
struct V0<'a> {
    s: &'a [u8],
    at: usize,
    depth: u32,
}

impl V0<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.at).copied()
    }
    fn next(&mut self) -> Option<u8> {
        let c = self.peek()?;
        self.at += 1;
        Some(c)
    }
    fn eat(&mut self, c: u8) -> bool {
        let yes = self.peek() == Some(c);
        self.at += yes as usize;
        yes
    }
    /// A base-62 number ended by `_` ("_" alone: 0).
    fn base62(&mut self) -> Option<u64> {
        if self.eat(b'_') {
            return Some(0);
        }
        let mut n = 0u64;
        loop {
            let c = self.next()?;
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'z' => c - b'a' + 10,
                b'A'..=b'Z' => c - b'A' + 36,
                b'_' => return n.checked_add(1),
                _ => return None,
            };
            n = n.checked_mul(62)?.checked_add(d as u64)?;
        }
    }
    fn disambiguator(&mut self) -> Option<()> {
        if self.eat(b's') {
            self.base62()?;
        }
        Some(())
    }
    fn ident(&mut self) -> Option<String> {
        self.disambiguator()?;
        let punycode = self.eat(b'u');
        let start = self.at;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.at += 1;
        }
        let n: usize = std::str::from_utf8(&self.s[start..self.at]).ok()?.parse().ok()?;
        self.eat(b'_');
        let id = std::str::from_utf8(self.s.get(self.at..self.at + n)?).ok()?.to_string();
        self.at += n;
        Some(if punycode { format!("{{{id}}}") } else { id })
    }
    /// What a back reference names, read where it points.
    fn backref<T>(&mut self, read: fn(&mut Self) -> Option<T>) -> Option<T> {
        let to = self.base62()? as usize;
        if to >= self.at || self.depth > 64 {
            return None;
        }
        let (back, depth) = (self.at, self.depth);
        self.at = to;
        self.depth += 1;
        let r = read(self);
        self.at = back;
        self.depth = depth;
        r
    }
    fn path(&mut self) -> Option<String> {
        match self.next()? {
            b'C' => self.ident(),
            b'N' => {
                let ns = self.next()?;
                let inner = self.path()?;
                let id = self.ident()?;
                Some(match (ns, id.is_empty()) {
                    (b'C', _) => format!("{inner}::{{closure}}"),
                    (_, true) => inner,
                    _ => format!("{inner}::{id}"),
                })
            }
            b'M' => {
                self.disambiguator()?;
                self.path()?;
                // (An inherent method reads as its type's path, as Windows names it.)
                self.ty()
            }
            b'X' => {
                self.disambiguator()?;
                self.path()?;
                let t = self.ty()?;
                let tr = self.path()?;
                Some(format!("<{t} as {tr}>"))
            }
            b'Y' => {
                let t = self.ty()?;
                let tr = self.path()?;
                Some(format!("<{t} as {tr}>"))
            }
            b'I' => {
                let p = self.path()?;
                let mut args = Vec::new();
                while !self.eat(b'E') {
                    args.push(self.generic_arg()?);
                }
                let args: Vec<String> = args.into_iter().flatten().collect();
                Some(if args.is_empty() { p } else { format!("{p}::<{}>", args.join(", ")) })
            }
            b'B' => self.backref(Self::path),
            _ => None,
        }
    }
    /// A generic argument (lifetimes: None, left out).
    fn generic_arg(&mut self) -> Option<Option<String>> {
        if self.eat(b'L') {
            self.base62()?;
            return Some(None);
        }
        if self.eat(b'K') {
            return self.konst().map(Some);
        }
        self.ty().map(Some)
    }
    fn konst(&mut self) -> Option<String> {
        if self.eat(b'B') {
            return self.backref(Self::konst);
        }
        if self.eat(b'p') {
            return Some("_".into());
        }
        let t = self.next()?;
        let neg = self.eat(b'n');
        let start = self.at;
        while self.peek().is_some_and(|c| c.is_ascii_hexdigit()) {
            self.at += 1;
        }
        let hex = std::str::from_utf8(&self.s[start..self.at]).ok()?.to_string();
        if !self.eat(b'_') {
            return None;
        }
        let v = u128::from_str_radix(if hex.is_empty() { "0" } else { &hex }, 16).ok()?;
        Some(match t {
            b'b' => (v != 0).to_string(),
            _ => format!("{}{v}", if neg { "-" } else { "" }),
        })
    }
    fn ty(&mut self) -> Option<String> {
        let c = self.peek()?;
        let basic = match c {
            b'a' => "i8", b'b' => "bool", b'c' => "char", b'd' => "f64", b'e' => "str", b'f' => "f32", b'h' => "u8", b'i' => "isize", b'j' => "usize", b'l' => "i32", b'm' => "u32", b'n' => "i128", b'o' => "u128", b's' => "i16", b't' => "u16", b'u' => "()", b'v' => "...", b'x' => "i64", b'y' => "u64", b'z' => "!", b'p' => "_",
            _ => "",
        };
        if !basic.is_empty() {
            self.at += 1;
            return Some(basic.into());
        }
        self.at += 1;
        match c {
            b'R' | b'Q' => {
                if self.eat(b'L') {
                    self.base62()?;
                }
                let t = self.ty()?;
                Some(format!("&{}{t}", if c == b'Q' { "mut " } else { "" }))
            }
            b'P' | b'O' => {
                let t = self.ty()?;
                Some(format!("*{} {t}", if c == b'O' { "mut" } else { "const" }))
            }
            b'A' => {
                let t = self.ty()?;
                let n = self.konst()?;
                Some(format!("[{t}; {n}]"))
            }
            b'S' => Some(format!("[{}]", self.ty()?)),
            b'T' => {
                let mut ts = Vec::new();
                while !self.eat(b'E') {
                    ts.push(self.ty()?);
                }
                Some(format!("({})", ts.join(", ")))
            }
            b'F' => {
                if self.eat(b'G') {
                    self.base62()?;
                }
                self.eat(b'U');
                if self.eat(b'K') {
                    if !self.eat(b'C') {
                        self.ident()?;
                    }
                }
                let mut ts = Vec::new();
                while !self.eat(b'E') {
                    ts.push(self.ty()?);
                }
                let ret = self.ty()?;
                Some(format!("fn({}) -> {ret}", ts.join(", ")))
            }
            b'D' => {
                if self.eat(b'G') {
                    self.base62()?;
                }
                let mut traits = Vec::new();
                while !self.eat(b'E') {
                    let mut t = self.path()?;
                    while self.eat(b'p') {
                        let id = self.ident()?;
                        let v = self.ty()?;
                        t = format!("{t}<{id} = {v}>");
                    }
                    traits.push(t);
                }
                if self.eat(b'L') {
                    self.base62()?;
                }
                Some(format!("dyn {}", traits.join(" + ")))
            }
            b'B' => self.backref(Self::ty),
            _ => {
                self.at -= 1;
                self.path()
            }
        }
    }
}

/// The function of this program holding `addr` and the offset into it.
fn image_symbol(addr: u64) -> Option<(&'static str, u64)> {
    let syms = image_symbols();
    let i = syms.partition_point(|s| s.0 <= addr).checked_sub(1)?;
    let (start, end, name) = &syms[i];
    (addr < *end).then(|| (name.as_str(), addr - start))
}

#[cfg(test)]
#[test]
fn this_programs_functions_are_named_from_its_own_symbol_table() {
    assert_eq!(demangle("_ZN6prism53gpu4exec10record_one17h0123456789abcdefE"), "prism5::gpu::exec::record_one");
    assert_eq!(demangle("_ZN4core3ptr46drop_in_place$LT$alloc..vec..Vec$LT$u8$GT$$GT$17h0123456789abcdefE"), "core::ptr::drop_in_place<alloc::vec::Vec<u8>>");
    assert_eq!(demangle("memcpy"), "memcpy");
    // (v0, from NBA's profile of 2026-12-23.)
    assert_eq!(demangle("_RNvMs2_NtNtCsegIEyOkgY3_6prism53gpu7shadersNtB5_6Reader3ptr.llvm.3989846775202891300"), "prism5::gpu::shaders::Reader::ptr");
    assert_eq!(
        demangle("_RINvXsQ_NtCs5jn76DfBWiN_4rdna8analysisNtB6_4ExprNtNtCsiNekjdl96nZ_4core4hash4Hash4hashNtNtCsdOVgV3yVJmJ_10prism_util2fx8FxHasherECsegIEyOkgY3_6prism5"),
        "<rdna::analysis::Expr as core::hash::Hash>::hash::<prism_util::fx::FxHasher>"
    );
    assert_eq!(demangle("_RNvNtNtNtCsegIEyOkgY3_6prism53gpu4exec4draw8draw_sig"), "prism5::gpu::exec::draw::draw_sig");
    assert_eq!(demangle("_RNvNtCs74EwnIr01Nv_8platform2os13WaitOnAddress"), "platform::os::WaitOnAddress");
    let here = this_programs_functions_are_named_from_its_own_symbol_table as usize as u64;
    let label = frame_label(here + 4);
    assert!(label.contains("this_programs_functions_are_named_from_its_own_symbol_table"), "{label}");
}
/// A host address: in this program, its function and the offset into it (from the program's
/// symbol table: its own functions are not exported, so `dladdr` would name a wrong neighbour),
/// else its offset in the program (`addr2line -e <the binary>`); elsewhere the library's symbol,
/// or the library and the offset.
pub fn host_symbol(addr: u64) -> String {
    let (b, e) = host_image();
    if (b..e).contains(&addr) {
        return match image_symbol(addr) {
            Some((name, off)) => format!("{name}+{off:#x}"),
            None => format!("prism5+{:#x}", addr - b),
        };
    }
    let mut info: libc::Dl_info = unsafe { std::mem::zeroed() };
    if unsafe { libc::dladdr(addr as _, &mut info) } == 0 {
        return format!("host {addr:#x}");
    }
    let lib = if info.dli_fname.is_null() { "?".into() } else { unsafe { std::ffi::CStr::from_ptr(info.dli_fname) }.to_string_lossy().rsplit('/').next().unwrap_or("?").to_string() };
    if !info.dli_sname.is_null() {
        format!("{lib}:{}+{:#x}", unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }.to_string_lossy(), addr.saturating_sub(info.dli_saddr as u64))
    } else {
        format!("{lib}+{:#x}", addr.saturating_sub(info.dli_fbase as u64))
    }
}
pub fn host_line(_addr: u64) -> Option<String> {
    None
}
/// A thread of this process blocked in a system call (a guest thread waiting in an HLE call): its
/// stack pointer from `/proc/self/task/<tid>/syscall`, then the first `depth` words above it that
/// are addresses in guest modules (likely return addresses: a scan, not an unwind, so a stale
/// value can appear). Linux only; None for a running thread or elsewhere.
pub fn sample_thread(tid: u32, depth: usize) -> Option<String> {
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string(format!("/proc/self/task/{tid}/syscall")).ok()?;
        // "<nr> <6 args> <sp> <pc>", or "running" / "-1 <sp> <pc>".
        let f: Vec<&str> = text.split_whitespace().collect();
        if f.len() < 3 || f[0] == "running" {
            return None;
        }
        let sp = u64::from_str_radix(f[f.len() - 2].trim_start_matches("0x"), 16).ok()?;
        const WORDS: usize = 8192;
        let mut buf = vec![0u64; WORDS];
        let local = libc::iovec { iov_base: buf.as_mut_ptr().cast(), iov_len: WORDS * 8 };
        let remote = libc::iovec { iov_base: sp as *mut libc::c_void, iov_len: WORDS * 8 };
        let n = unsafe { libc::process_vm_readv(libc::getpid(), &local, 1, &remote, 1, 0) };
        if n <= 0 {
            return None;
        }
        let hits: Vec<String> = buf[..n as usize / 8]
            .iter()
            .filter(|&&v| crate::loader::module_at(v).is_some())
            .take(depth)
            .map(|&v| crate::loader::describe_addr(v))
            .collect();
        return Some(format!("guest (stack scan from {sp:#x}): {}", if hits.is_empty() { "(none)".into() } else { hits.join(" <- ") }));
    }
    #[allow(unreachable_code)]
    {
        let _ = (tid, depth);
        None
    }
}
/// The host return addresses (innermost first, at most 24; the first the interrupted
/// instruction) of a running thread of this process, and, with `depth` > 0, that instruction
/// when it is guest code (no deeper guest frames: guest code has no unwind tables). The thread
/// walks its own stack in a signal handler (`SAMPLE_SIGNAL`); None if it did not answer within
/// 100 ms. One sample at a time. Linux only. (Until 2026-12-23 always None: `DS_PROFILE_GPU`'s
/// function profiles were empty on Linux.)
///
/// The walk (`_Unwind_Backtrace`) finds unwind tables through the C library's lock-free
/// `_dl_find_object` (glibc 2.35 on, libgcc 12 on; the evo's libgcc imports no
/// `dl_iterate_phdr`), so it takes no loader lock the interrupted thread could hold (R2,
/// 2026-12-23). Should a walk still not end within 100 ms, its slot is retired (the sampler
/// goes on with the next; after `SAMPLE_SLOTS` such, sampling ends) and that thread is not
/// sampled again.
pub fn sample_frames(tid: u32, depth: usize) -> Option<(Vec<u64>, Vec<u64>)> {
    #[cfg(target_os = "linux")]
    {
        use std::sync::atomic::Ordering::*;
        static ONE: parking_lot::Mutex<Vec<u32>> = parking_lot::Mutex::new(Vec::new());
        let mut stuck = ONE.lock();
        if stuck.contains(&tid) {
            return None;
        }
        install_sample_handler()?;
        // (Names found outside the handler.)
        let _ = image_symbols();
        let s = SAMPLES.iter().find(|s| s.state.load(Acquire) == S_IDLE)?;
        s.n.store(0, Relaxed);
        s.tid.store(tid, Relaxed);
        s.state.store(S_ASKED, Release);
        let sig = libc::SIGRTMIN() + SAMPLE_SIGNAL;
        if unsafe { libc::syscall(libc::SYS_tgkill, libc::getpid(), tid as libc::c_int, sig) } != 0 {
            s.state.store(S_IDLE, Release);
            return None;
        }
        let t0 = std::time::Instant::now();
        loop {
            let late = t0.elapsed() > std::time::Duration::from_millis(100);
            match s.state.load(Acquire) {
                S_DONE => break,
                // (Not begun: withdrawn, a late handler leaves it be.)
                S_ASKED if late => {
                    if s.state.compare_exchange(S_ASKED, S_IDLE, AcqRel, Acquire).is_ok() {
                        return None;
                    }
                }
                // (Begun and not ended: the slot is the thread's for good.)
                S_WALKING if late => {
                    if s.state.compare_exchange(S_WALKING, S_RETIRED, AcqRel, Acquire).is_ok() {
                        stuck.push(tid);
                        crate::error!("exception: thread {tid} did not finish walking its stack in 100 ms; not sampled again");
                        return None;
                    }
                }
                _ => std::thread::yield_now(),
            }
        }
        let n = s.n.load(Acquire).min(SAMPLE_FRAMES);
        let host: Vec<u64> = (0..n).map(|i| s.frames[i].load(Relaxed)).collect();
        s.state.store(S_IDLE, Release);
        let guest = match host.first() {
            Some(&ip) if depth > 0 && crate::loader::module_at(ip).is_some() => vec![ip],
            _ => Vec::new(),
        };
        return Some((host, guest));
    }
    #[allow(unreachable_code)]
    {
        let _ = (tid, depth);
        None
    }
}

/// `sample_frames`' signal: SIGRTMIN + this.
#[cfg(target_os = "linux")]
const SAMPLE_SIGNAL: libc::c_int = 3;
#[cfg(target_os = "linux")]
const SAMPLE_FRAMES: usize = 24;
#[cfg(target_os = "linux")]
const SAMPLE_SLOTS: usize = 4;
#[cfg(target_os = "linux")]
const S_IDLE: u32 = 0;
#[cfg(target_os = "linux")]
const S_ASKED: u32 = 1;
#[cfg(target_os = "linux")]
const S_WALKING: u32 = 2;
#[cfg(target_os = "linux")]
const S_DONE: u32 = 3;
/// A slot whose walk did not end in time: never used again.
#[cfg(target_os = "linux")]
const S_RETIRED: u32 = 4;

/// A sample: its state, the thread asked, and the frames it wrote.
#[cfg(target_os = "linux")]
struct Sample {
    state: std::sync::atomic::AtomicU32,
    tid: std::sync::atomic::AtomicU32,
    n: std::sync::atomic::AtomicUsize,
    frames: [std::sync::atomic::AtomicU64; SAMPLE_FRAMES],
}

#[cfg(target_os = "linux")]
static SAMPLES: [Sample; SAMPLE_SLOTS] = [const {
    Sample {
        state: std::sync::atomic::AtomicU32::new(S_IDLE),
        tid: std::sync::atomic::AtomicU32::new(0),
        n: std::sync::atomic::AtomicUsize::new(0),
        frames: [const { std::sync::atomic::AtomicU64::new(0) }; SAMPLE_FRAMES],
    }
}; SAMPLE_SLOTS];

#[cfg(target_os = "linux")]
fn install_sample_handler() -> Option<()> {
    static DONE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    DONE.get_or_init(|| unsafe {
        let mut sa: libc::sigaction = std::mem::zeroed();
        sa.sa_sigaction = sample_handler as usize;
        sa.sa_flags = libc::SA_SIGINFO | libc::SA_RESTART;
        libc::sigemptyset(&mut sa.sa_mask);
        libc::sigaction(libc::SIGRTMIN() + SAMPLE_SIGNAL, &sa, std::ptr::null_mut()) == 0
    })
    .then_some(())
}

#[cfg(target_os = "linux")]
#[allow(non_camel_case_types)]
type _Unwind_Context = libc::c_void;
#[cfg(target_os = "linux")]
unsafe extern "C" {
    fn _Unwind_Backtrace(trace: extern "C" fn(*mut _Unwind_Context, *mut libc::c_void) -> libc::c_int, arg: *mut libc::c_void) -> libc::c_int;
    fn _Unwind_GetIP(ctx: *mut _Unwind_Context) -> usize;
}

/// The sampled thread's handler: its slot (asked for this thread), the interrupted
/// instruction, then the return addresses below it (`_Unwind_Backtrace` from here passes the
/// handler's own frames and the signal frame, which are skipped up to the interrupted
/// instruction).
#[cfg(target_os = "linux")]
extern "C" fn sample_handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, ctx: *mut libc::c_void) {
    use std::sync::atomic::Ordering::*;
    let errno = unsafe { *libc::__errno_location() };
    let me = unsafe { libc::syscall(libc::SYS_gettid) } as u32;
    let Some(s) = SAMPLES.iter().find(|s| s.tid.load(Relaxed) == me && s.state.compare_exchange(S_ASKED, S_WALKING, AcqRel, Acquire).is_ok()) else {
        unsafe { *libc::__errno_location() = errno };
        return;
    };
    let uc = unsafe { &*(ctx as *const libc::ucontext_t) };
    let ip = uc.uc_mcontext.gregs[libc::REG_RIP as usize] as u64;
    s.frames[0].store(ip, Relaxed);
    s.n.store(1, Relaxed);
    struct Walk {
        ip: u64,
        seen: bool,
        s: &'static Sample,
    }
    extern "C" fn each(c: *mut _Unwind_Context, arg: *mut libc::c_void) -> libc::c_int {
        let w = unsafe { &mut *(arg as *mut Walk) };
        let at = unsafe { _Unwind_GetIP(c) } as u64;
        if !w.seen {
            // (The signal frame's own place is the interrupted instruction.)
            w.seen = at == w.ip;
            return 0;
        }
        let n = w.s.n.load(Relaxed);
        if at == 0 || n >= SAMPLE_FRAMES {
            return 5; // _URC_END_OF_STACK
        }
        w.s.frames[n].store(at, Relaxed);
        w.s.n.store(n + 1, Relaxed);
        0
    }
    let mut w = Walk { ip, seen: false, s };
    unsafe { _Unwind_Backtrace(each, &mut w as *mut Walk as *mut libc::c_void) };
    // (Retired meanwhile: the sampler gave up on it; left so.)
    let _ = s.state.compare_exchange(S_WALKING, S_DONE, AcqRel, Acquire);
    unsafe { *libc::__errno_location() = errno };
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn a_running_thread_is_sampled_down_its_stack() {
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::*};
    static STOP: AtomicBool = AtomicBool::new(false);
    static TID: AtomicU32 = AtomicU32::new(0);
    #[inline(never)]
    fn spin_here_for_the_sampler() -> u64 {
        let mut x = 1u64;
        while !STOP.load(Relaxed) {
            x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
        }
        x
    }
    #[inline(never)]
    fn the_caller_of_the_spin() -> u64 {
        std::hint::black_box(spin_here_for_the_sampler()) + 1
    }
    let h = std::thread::spawn(|| {
        TID.store(unsafe { libc::gettid() } as u32, Release);
        the_caller_of_the_spin()
    });
    while TID.load(Acquire) == 0 {
        std::thread::yield_now();
    }
    std::thread::sleep(std::time::Duration::from_millis(20));
    let mut found = (false, false);
    for _ in 0..20 {
        let (host, guest) = sample_frames(TID.load(Acquire), 1).expect("the thread answers");
        assert!(guest.is_empty());
        let labels: Vec<String> = host.iter().map(|&a| frame_label(a)).collect();
        found.0 |= labels.first().is_some_and(|l| l.contains("spin_here_for_the_sampler"));
        found.1 |= labels.iter().any(|l| l.contains("the_caller_of_the_spin"));
        if found == (true, true) {
            break;
        }
    }
    STOP.store(true, Relaxed);
    h.join().unwrap();
    assert_eq!(found, (true, true), "the spinning function and its caller");
}
pub fn arm_watch_current_thread(_guest: bool) {}
pub fn arm_watch_here(_guest: bool) {}
pub fn set_watch(_slot: usize, _addr: u64, _rw: u32, _len: u32, _guest_only: bool) -> usize {
    crate::warn!("hardware watchpoints unavailable on Linux");
    0
}
pub fn race_watch(_addr: u64, _len: u64) {
    crate::warn!("race watchpoints unavailable on Linux");
}
pub fn race_unwatch() -> Vec<String> {
    Vec::new()
}
pub fn current_guest_returns(depth: usize, readable: &dyn Fn(u64) -> bool) -> Vec<u64> {
    let mut rbp = crate::hostarch::frame_pointer();
    let mut out = Vec::new();
    for _ in 0..depth.min(128) {
        let mut frame = [0u64; 2];
        let mut n = 0;
        if !readable(rbp)
            || unsafe {
                crate::platform::os::ReadProcessMemory(
                    crate::platform::os::INVALID_HANDLE_VALUE,
                    rbp as _,
                    frame.as_mut_ptr().cast(),
                    16,
                    &mut n,
                )
            } == 0
        {
            break;
        }
        if frame[1] >= crate::mem::GUEST_BASE && frame[1] < crate::mem::GUEST_END {
            out.push(frame[1]);
        }
        if frame[0] <= rbp || frame[0] - rbp > 16 << 20 {
            break;
        }
        rbp = frame[0];
    }
    out
}
pub fn current_guest_frames(depth: usize) -> Vec<String> {
    current_guest_returns(depth, &|a| a >= 0x10000)
        .into_iter()
        .map(describe_guest)
        .collect()
}

/// Read through the kernel so a diagnostic text hook cannot fault on an invalid string.
pub(crate) unsafe fn peek_string(a: u64, wide: bool) -> String {
    let mut bytes = [0u8; 240];
    let mut n = 0;
    unsafe { crate::platform::os::ReadProcessMemory(-1isize as _, a as _, bytes.as_mut_ptr().cast(), bytes.len(), &mut n); }
    if wide {
        String::from_utf16_lossy(&bytes[..n].chunks_exact(2).map(|b| u16::from_le_bytes([b[0],b[1]])).take_while(|&v| v != 0).collect::<Vec<_>>())
    } else {
        String::from_utf8_lossy(&bytes[..n].split(|&b| b == 0).next().unwrap_or_default()).into_owned()
    }
}
