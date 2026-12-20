//! A module's image as the loader lays it out: its loadable segments at their addresses from
//! the image's start (base 0), its code segment, and its functions.

use sce_elf::{Module, PT_GNU_EH_FRAME, PT_LOAD, PT_SCE_RELRO};

const PF_X: u32 = 1;

pub struct Image {
    /// The image's bytes from address 0 (the loader's base) to its last segment's end.
    pub bytes: Vec<u8>,
    /// The executable segment, `[start, end)`.
    pub code: (u64, u64),
    /// The entry point.
    pub entry: u64,
    /// `.eh_frame_hdr`'s address, if the module has one.
    pub eh_frame_hdr: Option<u64>,
    /// The writable segments, `[start, end)` each.
    pub writable: Vec<(u64, u64)>,
    /// The relocations the loader applies (data and PLT).
    pub relocs: Vec<Reloc>,
    /// The module's defined symbols with a value: (name, address).
    pub symbols: Vec<(String, u64)>,
    /// The module's initialization and finalization functions (`DT_INIT`, `DT_FINI`).
    pub init: Vec<u64>,
    /// The functions, where given rather than read from `.eh_frame` (code built in tests).
    pub function_list: Option<Vec<(u64, u64)>>,
}

/// A relocation: the 64-bit word at `offset` becomes `addend` plus the image's base
/// (`symbol` None), or plus the symbol's address (`symbol` Some: its address in this image if it
/// defines it, else an import).
#[derive(Clone, Debug)]
pub struct Reloc {
    pub offset: u64,
    pub addend: i64,
    pub symbol: Option<Option<u64>>,
    pub name: String,
}

impl Image {
    /// The image's bytes as loaded at `base`: relocations applied, imports bound to `import`.
    pub fn relocated(&self, base: u64, import: u64) -> Vec<u8> {
        let mut b = self.bytes.clone();
        for r in &self.relocs {
            let v = match r.symbol {
                None => base.wrapping_add(r.addend as u64),
                Some(Some(a)) => base.wrapping_add(a).wrapping_add(r.addend as u64),
                Some(None) => import,
            };
            if let Some(w) = b.get_mut(r.offset as usize..r.offset as usize + 8) {
                w.copy_from_slice(&v.to_le_bytes());
            }
        }
        b
    }
}

impl Image {
    /// A module file's bytes (a SELF container or an ELF) laid out as an image.
    pub fn from_file(bytes: Vec<u8>) -> Result<Image, String> {
        let bytes = if dsconfig::self_file::is_self(&bytes) { dsconfig::self_file::decrypted_elf(&bytes)? } else { bytes };
        let m = Module::parse(bytes).map_err(|e| format!("{e:?}"))?;
        let size = usize::try_from(m.image_span(0x4000).map_err(|e| e.to_string())?).map_err(|_| "image too large")?;
        let mut img = Vec::new();
        img.try_reserve_exact(size).map_err(|e| format!("allocating the image: {e}"))?;
        img.resize(size, 0u8);
        let (mut code, mut eh, mut writable) = ((0, 0), None, Vec::new());
        for (i, ph) in m.phdrs.iter().enumerate() {
            match ph.p_type {
                PT_LOAD | PT_SCE_RELRO => {
                    if let Some(d) = m.segment_data(i) {
                        let at = usize::try_from(ph.p_vaddr).map_err(|_| "segment address too large")?;
                        let end = at.checked_add(d.len()).ok_or("segment end overflow")?;
                        img.get_mut(at..end).ok_or("segment outside image")?.copy_from_slice(d);
                    }
                    if ph.p_flags & PF_X != 0 {
                        code = (ph.p_vaddr, ph.p_vaddr + ph.p_memsz);
                    }
                    if ph.p_flags & 2 != 0 {
                        writable.push((ph.p_vaddr, ph.p_vaddr + ph.p_memsz));
                    }
                }
                PT_GNU_EH_FRAME => eh = Some(ph.p_vaddr),
                _ => {}
            }
        }
        let (mut relocs, mut symbols, mut init) = (Vec::new(), Vec::new(), Vec::new());
        if let Ok(d) = m.dynamic() {
            init.extend(d.init.iter().chain(d.fini.iter()).copied());
            for r in d.relas.iter().chain(d.plt_relas.iter()) {
                use sce_elf::reloc;
                let sym = d.symbols.get(r.sym());
                let symbol = match r.r_type() {
                    reloc::RELATIVE => None,
                    reloc::R64 | reloc::GLOB_DAT | reloc::JUMP_SLOT => Some(sym.filter(|s| s.is_defined()).map(|s| s.value)),
                    _ => continue,
                };
                relocs.push(Reloc { offset: r.offset, addend: if matches!(r.r_type(), reloc::JUMP_SLOT | reloc::GLOB_DAT) { 0 } else { r.addend }, symbol, name: sym.map(|s| s.name.clone()).unwrap_or_default() });
            }
            for s in &d.symbols {
                if s.is_defined() && s.value != 0 {
                    symbols.push((s.name.clone(), s.value));
                }
            }
        }
        Ok(Image { bytes: img, code, entry: m.ehdr.e_entry, eh_frame_hdr: eh, writable, relocs, symbols, init, function_list: None })
    }

    /// The functions `.eh_frame` describes, `[start, end)` each, sorted.
    pub fn functions(&self) -> Result<Vec<(u64, u64)>, String> {
        if let Some(f) = &self.function_list {
            return Ok(f.clone());
        }
        let Some(hdr) = self.eh_frame_hdr else { return Ok(Vec::new()) };
        let view = crate::ehframe::Image { base: 0, bytes: &self.bytes };
        let mut f = crate::ehframe::function_ranges(&view, hdr)?;
        f.sort_unstable();
        Ok(f)
    }
}

impl Image {
    /// Every instruction of every function, decoded in order.
    pub fn instructions(&self) -> Result<Vec<iced_x86::Instruction>, String> {
        let mut out = Vec::new();
        for (s, e) in self.functions()? {
            let mut d = iced_x86::Decoder::with_ip(64, &self.bytes[s as usize..e as usize], s, iced_x86::DecoderOptions::NONE);
            while d.can_decode() {
                let i = d.decode();
                if !i.is_invalid() {
                    out.push(i);
                }
            }
        }
        Ok(out)
    }
}
