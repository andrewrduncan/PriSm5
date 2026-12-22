// Offline proof-only replay. Inputs are little-endian raw guest programs.
// Rsrc1, rsrc2 and code base are supplied as hex arguments. HostPatched
// bypasses descriptor conversion, so output must never be submitted.
use rdna::reenc::{prepare_gfx12_preallocated_single_instance, Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, NativeGfx};
use std::{env, fs, path::Path};

#[test]
#[ignore = "local CPU replay requires guest programs and LLVM"]
fn replay() {
    let arguments = env::var("NGG_ARGS").unwrap();
    let mut args = arguments.split_whitespace();
    let mut hex = || u64::from_str_radix(args.next().unwrap().trim_start_matches("0x"), 16).unwrap();
    let launch = GraphicsLaunch {
        rsrc1: hex().try_into().unwrap(),
        rsrc2: hex().try_into().unwrap(),
        code_base: hex(),
        wave: 64,
        host: NativeGfx::Gfx12,
        stage: GraphicsStage::Primitive,
    };
    let mut total = 0;
    let mut accepted = 0;
    for file in args {
        let bytes = fs::read(&file).unwrap();
        assert_eq!(bytes.len() % 4, 0);
        let words: Vec<_> = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap())).collect();
        total += 1;
        let name = Path::new(&file).file_stem().unwrap().to_str().unwrap();
        match GraphicsPlan::new(&words, launch).and_then(|plan|
            prepare_gfx12_preallocated_single_instance(&plan, Descriptors::HostPatched, 1, 0, None, &[])) {
            Ok(p) => {
                accepted += 1;
                println!("{name} accepted {} words", p.common_words.len());
                if let Some(dir) = env::var_os("LISTINGS") {
                    fs::write(Path::new(&dir).join(format!("{name}.s")), p.listing).unwrap();
                }
            }
            Err(e) => println!("{name} refused {}", e.0),
        }
    }
    assert_ne!(total, 0);
    println!("accepted {accepted}/{total}, descriptor conversion omitted");
}
