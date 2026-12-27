//! Export deterministic mirror/table fixtures for byte-for-byte baseline comparisons.
use rdna::{analysis, asm::{Asm, Src::*}, coverage, translate::{self, ResSpec, Spec}, Enc};
fn save(dir: &std::path::Path, name: &str, words: &[u32]) {
    std::fs::write(dir.join(format!("{name}.spv")), words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>()).unwrap();
}
fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("output directory"));
    std::fs::create_dir_all(&dir).unwrap();
    if std::env::args().any(|s| s == "--areas") {
        let a = translate::PT_END + 5 * translate::AREA_UNIT;
        assert!(translate::set_extra_areas(&[(a, a + translate::AREA_UNIT)]));
    }
    let mut buffer = Asm::new();
    buffer.mubuf("buffer_load_dword", 4, 0, 0, I(0), 0, true, false);
    buffer.mubuf("buffer_store_dword", 4, 0, 4, I(0), 0, true, false);
    buffer.end();
    let mut global = Asm::new();
    global.global("global_load_dword", 4, 0, 0, Some(0), 0);
    global.global("global_store_dword", 0, 0, 4, Some(0), 0);
    global.end();
    let row = coverage::reference().into_iter().find(|r| r.enc == Enc::Smem && r.name == "s_load_dword").unwrap();
    let scalar = coverage::program(&row, None).unwrap();
    let buffer = buffer.words();
    let global = global.words();
    for packed in [false, true] {
        translate::set_block_packed(packed);
        for (name, words) in [("buffer", buffer.clone()), ("global", global.clone()), ("scalar", scalar.clone())] {
            let code = rdna::decode_program(&words).unwrap();
            let plan = analysis::analyze(&code, 16, 0);
            for linear in [false, true] {
                for marks in [false, true] {
                    let mut spec = Spec::compute([64, 1, 1]);
                    spec.user_sgprs = 16;
                    spec.addresses = true;
                    spec.gpu_loads = (1u64 << plan.loads.len().min(63)) - 1;
                    spec.gpu_res = plan.resources.iter().enumerate().filter(|(_, r)| r.kind == analysis::ResKind::Buffer && r.read && !r.written).fold(0, |bits, (r, _)| bits | 1 << r);
                    spec.resources = plan.resources.iter().map(|r| if r.kind == analysis::ResKind::Global { ResSpec::Global } else { ResSpec::Buffer { format: 77, dst_sel: 0xfac } }).collect();
                    spec.pt_linear = linear;
                    spec.write_marks = marks;
                    let out = translate::translate(&code, &plan, &spec).unwrap();
                    assert!(out.warnings.is_empty(), "{name}: {:?}", out.warnings);
                    save(&dir, &format!("{name}-packed{packed}-linear{linear}-marks{marks}"), &out.spirv);
                }
            }
        }
        for (name, words) in [
            ("gather", rdna::kernels::mirror_gather()),
            ("scatter", rdna::kernels::mirror_scatter()),
            ("scatter-counting", rdna::kernels::mirror_scatter_counting()),
            ("scatter-held", rdna::kernels::mirror_scatter_held()),
            ("scatter-same", rdna::kernels::mirror_scatter_same_skip()),
        ] { save(&dir, &format!("{name}-packed{packed}"), &words); }
    }
}
