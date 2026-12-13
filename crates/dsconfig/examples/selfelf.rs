//! Writes the ELF a game file's SELF container holds (its segments decrypted in the dump), for
//! disassembly; a file that is not a SELF is copied as it is.
//!     cargo run --release -p dsconfig --example selfelf -- <eboot.bin or .prx> <out.elf>
use dsconfig::self_file;

fn main() {
    let mut a = std::env::args().skip(1);
    let (src, out) = (a.next().expect("usage: selfelf <in> <out>"), a.next().expect("usage: selfelf <in> <out>"));
    let bytes = std::fs::read(&src).expect("read input");
    let elf = if self_file::is_self(&bytes) { self_file::decrypted_elf(&bytes).expect("rebuild the ELF") } else { bytes };
    std::fs::write(&out, &elf).expect("write output");
    println!("{out}: {} bytes", elf.len());
}
