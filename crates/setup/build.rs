// The program icon (assets/prism5.ico) in the Windows setup app through the MSVC linker; no
// resource compiler needed.
include!("../icon_res.rs");

fn main() {
    link_icon(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/prism5.ico"));
}
