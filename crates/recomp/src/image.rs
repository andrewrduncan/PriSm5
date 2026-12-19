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
}

impl Image {
    /// A module file's bytes (a SELF container or an ELF) laid out as an image.
    pub fn from_file(bytes: Vec<u8>) -> Result<Image, String> {
        let bytes = if dsconfig::self_file::is_self(&bytes) { dsconfig::self_file::decrypted_elf(&bytes)? } else { bytes };
        let m = Module::parse(bytes).map_err(|e| format!("{e:?}"))?;
        let mut img = vec![0u8; m.image_span(0x4000) as usize];
        let (mut code, mut eh) = ((0, 0), None);
        for (i, ph) in m.phdrs.iter().enumerate() {
            match ph.p_type {
                PT_LOAD | PT_SCE_RELRO => {
                    if let Some(d) = m.segment_data(i) {
                        let at = ph.p_vaddr as usize;
                        img[at..at + d.len()].copy_from_slice(d);
                    }
                    if ph.p_flags & PF_X != 0 {
                        code = (ph.p_vaddr, ph.p_vaddr + ph.p_memsz);
                    }
                }
                PT_GNU_EH_FRAME => eh = Some(ph.p_vaddr),
                _ => {}
            }
        }
        Ok(Image { bytes: img, code, entry: m.ehdr.e_entry, eh_frame_hdr: eh })
    }

    /// The functions `.eh_frame` describes, `[start, end)` each, sorted.
    pub fn functions(&self) -> Result<Vec<(u64, u64)>, String> {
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
