// The program icon (`link_icon`), shared with the launcher's build script.
include!("../icon_res.rs");
include!("../rdna/source_hash.rs");

/// The shipped shader recipe lists (`gpu::precompile::shared::loading`): each
/// `assets/shader-recipes/<title ID>/<content version>.jsonl.zst` there is.
fn shader_recipe_lists() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/shader-recipes");
    println!("cargo:rerun-if-changed={}", dir.display());
    let names = |d: &std::path::Path| {
        let mut v: Vec<_> = std::fs::read_dir(d).expect("shader recipe lists").map(|e| e.unwrap()).filter(|e| !e.file_name().to_string_lossy().starts_with('.')).map(|e| (e.file_name().into_string().unwrap(), e.path())).collect();
        v.sort();
        v
    };
    let mut rows = String::new();
    for (id, d) in names(&dir).into_iter().filter(|d| d.1.is_dir()) {
        for (file, path) in names(&d) {
            if let Some(version) = file.strip_suffix(".jsonl.zst") {
                rows += &format!("    ({id:?}, {version:?}, include_bytes!({:?})),\n", path.to_str().unwrap());
            }
        }
    }
    let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("shader_recipes.rs");
    std::fs::write(out, format!("&[\n{rows}]\n")).unwrap();
}

fn main() {
    use std::hash::{Hash, Hasher};

    let mut graphics_contract = std::collections::hash_map::DefaultHasher::new();
    for path in [
        "src/gpu/hal/api_gpu.rs",
        "src/gpu/hal/bind.rs",
        "src/gpu/hal/format.rs",
        "src/gpu/hal/gfx_replay.rs",
        "src/gpu/hal/mod.rs",
        "src/gpu/hal/state.rs",
        "src/gpu/hal/vulkan.rs",
        "src/gpu/hal/vulkan_gpu.rs",
        "src/gpu/exec.rs",
        "src/gpu/exec/draw.rs",
        "src/gpu/pcache.rs",
    ] {
        println!("cargo:rerun-if-changed={path}");
        without_cr(std::fs::read(path).expect("graphics replay contract source")).hash(&mut graphics_contract);
    }
    println!("cargo:rustc-env=PRISM5_GFX_CONTRACT={:016x}", graphics_contract.finish());

    // The source that says which programs are refused (`gpu::refusals`).
    let mut rules = std::collections::hash_map::DefaultHasher::new();
    println!("cargo:rerun-if-changed=src/gpu/shaders.rs");
    without_cr(std::fs::read("src/gpu/shaders.rs").expect("the refusal rules' source")).hash(&mut rules);
    println!("cargo:rustc-env=PRISM5_REFUSAL_RULES={:016x}", rules.finish());

    // A profile-instrumented build for PGO passes `--cfg prism5_pgo_gen` with
    // `-Cprofile-generate` (docs/WORKFLOW.md).
    println!("cargo::rustc-check-cfg=cfg(prism5_pgo_gen)");
    // The GPU backend (`gpu::hal::B`): `gpu_metal` on macOS with the `metal` feature (the proven
    // Metal path), else `gpu_vulkan`. `metal-native` (the work-list backend, crates/backend-metal)
    // builds the core against Vulkan's hal and does not use it. Code that only the Vulkan backend
    // has is `#[cfg(gpu_vulkan)]`.
    println!("cargo::rustc-check-cfg=cfg(gpu_vulkan)");
    println!("cargo::rustc-check-cfg=cfg(gpu_metal)");
    let macos = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    let metal = macos && std::env::var_os("CARGO_FEATURE_METAL").is_some() && std::env::var_os("CARGO_FEATURE_METAL_NATIVE").is_none();
    println!("cargo::rustc-cfg={}", if metal { "gpu_metal" } else { "gpu_vulkan" });
    // The release version (the workspace's, Cargo.toml at the root): `PRISM5_VERSION`. The
    // crate's own version stays fixed (its Cargo.toml says why).
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../Cargo.toml");
    println!("cargo:rerun-if-changed={}", root.display());
    let text = std::fs::read_to_string(&root).expect("the workspace's Cargo.toml");
    let version = text
        .split("[workspace.package]")
        .nth(1)
        .and_then(|t| t.lines().find_map(|l| l.trim().strip_prefix("version = \"").and_then(|v| v.strip_suffix('"'))))
        .expect("[workspace.package] version");
    println!("cargo:rustc-env=PRISM5_VERSION={version}");
    // Keep bottom-up allocations (heaps, stacks) in the low 4 GiB so the guest
    // address range (16 GiB .. 8 TiB) can be reserved at startup. Image ASLR stays on.
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-arg-bins=/HIGHENTROPYVA:NO");
    } else if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        // (The same for the GNU-style linkers. Without it 100 of 129 starts of such builds found
        // stacks and heaps in the guest range, 14 of them below 128 GiB, where titles' memory goes.)
        println!("cargo:rustc-link-arg-bins=-Wl,--disable-high-entropy-va");
    }
    // macOS: the statically linked SDL3 references the system's Swift libraries by @rpath.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        println!("cargo:rustc-link-arg-bins=-Wl,-rpath,/usr/lib/swift");
    }
    // The program icon, also the game window's (`gpu::vk::window`).
    link_icon(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/prism5.ico"));

    shader_recipe_lists();

    // Audio decoders (third_party/, see THIRD_PARTY.md).
    let tp = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party");
    let at9 = tp.join("libatrac9/src");
    let mut b = cc::Build::new();
    b.define("COMPILING_DLL", None).warnings(false).opt_level(2);
    for f in std::fs::read_dir(&at9).expect("libatrac9 sources") {
        let p = f.unwrap().path();
        if p.extension().is_some_and(|e| e == "c") {
            println!("cargo:rerun-if-changed={}", p.display());
            b.file(p);
        }
    }
    b.compile("atrac9");
    let mp3 = tp.join("minimp3");
    println!("cargo:rerun-if-changed={}", mp3.join("ds_mp3.c").display());
    cc::Build::new().file(mp3.join("ds_mp3.c")).include(&mp3).warnings(false).opt_level(2).compile("dsmp3");
    // libopus, the decoder only (third_party/libopus/PRISM5-CHANGES.md). Its scratch memory is a
    // global block, not the stack: it runs on the title's threads (`hle::libs::ajm`, `OPUS`).
    let opus = tp.join("libopus");
    let mut b = cc::Build::new();
    b.define("OPUS_BUILD", None).define("NONTHREADSAFE_PSEUDOSTACK", None).define("HAVE_LRINT", None).define("HAVE_LRINTF", None);
    b.warnings(false).opt_level(2);
    for d in ["include", "celt", "silk", "."] {
        b.include(opus.join(d));
    }
    println!("cargo:rerun-if-changed={}", opus.display());
    for d in ["src", "celt", "silk", "."] {
        for f in std::fs::read_dir(opus.join(d)).expect("libopus sources") {
            let p = f.unwrap().path();
            if p.extension().is_some_and(|e| e == "c") {
                b.file(p);
            }
        }
    }
    b.compile("dsopus");
}
