//! rdnadis <file.bin>...   disassembles RDNA (gfx10) shader binaries; with
//! several files, prints only a summary (unknown opcodes, instruction mix).

use std::collections::BTreeMap;

/// Descriptor inputs for the native assembler. Memory provenance describes a set of candidate
/// scalar loads, not a proof that an in-place rewrite preserves non-descriptor uses.
fn print_native_plan(code: &[rdna::Inst], plan: &rdna::analysis::Plan) {
    use rdna::analysis::Prov;
    use rdna::Enc;

    let number = |v: Option<u32>| v.map_or_else(|| "null".into(), |n| n.to_string());
    let mut load_sites: Vec<(u32, usize)> = plan.inst_load.iter().map(|(&pc, &index)| (pc, index)).collect();
    load_sites.sort_unstable();
    let dword = |p: &Prov| match p {
        Prov::User(s) => format!(r#"{{"kind":"user","sgpr":{s}}}"#),
        Prov::Const(v) => format!(r#"{{"kind":"constant","value":{v}}}"#),
        Prov::Table(pc, word) => format!(r#"{{"kind":"table","pc":{pc},"dword":{word}}}"#),
        Prov::Mem(ptr, offset) => {
            let sites: Vec<_> = load_sites.iter().filter_map(|&(pc, index)| {
                let load = &plan.loads[index];
                let byte = offset.checked_sub(load.offset)?;
                (&load.ptr == ptr && byte % 4 == 0 && byte / 4 < load.dwords)
                    .then(|| format!(r#"{{"pc":{pc},"dword":{}}}"#, byte / 4))
            }).collect();
            format!(r#"{{"kind":"memory","candidate_loads":[{}]}}"#, sites.join(","))
        }
        _ => r#"{"kind":"unresolved"}"#.into(),
    };
    let resources: Vec<_> = plan.resources.iter().enumerate().map(|(index, r)| {
        let words: Vec<_> = r.dwords.iter().map(&dword).collect();
        format!(r#"{{"kind":"{:?}","read":{},"written":{},"formatted":{},"runtime":{},"open":{},"picked":{},"approximate_sampler":{},"table_pc":{},"dwords":[{}]}}"#,
            r.kind, r.read, r.written, r.formatted, r.runtime, r.open, r.picked, plan.approximate_samplers.contains(&index), number(r.table), words.join(","))
    }).collect();
    let pcs: Vec<_> = code.iter().filter(|i| plan.inst_res.contains_key(&i.pc)).map(|i| i.pc).collect();
    let scratch = rdna::reenc::scratch_sgprs_before(code, &pcs).ok();
    let uses: Vec<_> = code.iter().filter_map(|i| {
        let &(resource, sampler) = plan.inst_res.get(&i.pc)?;
        let base = match i.enc {
            Enc::Mubuf | Enc::Mtbuf => Some(i.buf_srsrc()),
            Enc::Smem => Some(i.smem_sbase()),
            Enc::Mimg => Some(i.mimg_srsrc()),
            Enc::Global | Enc::Scratch | Enc::Flat => Some(i.flat_saddr()),
            _ => None,
        };
        let sampler_base = sampler.filter(|_| i.enc == Enc::Mimg).map(|_| i.mimg_ssamp() as u32);
        let mask = scratch.as_ref().and_then(|m| m.get(&i.pc)).map_or_else(|| "null".into(), |m| format!(r#""{m:032x}""#));
        Some(format!(r#"{{"pc":{},"resource":{resource},"sgpr_base":{},"sampler":{},"sampler_base":{},"scratch_sgprs":{mask}}}"#,
            i.pc, number(base.map(u32::from)), number(sampler.map(|s| s as u32)), number(sampler_base)))
    }).collect();
    println!(r#"{{"version":1,"analysis_errors":{},"resources":[{}],"uses":[{}]}}"#,
        plan.errors.len(), resources.join(","), uses.join(","));
}

#[cfg(target_os = "linux")]
fn with_native_snapshots<T>(args: &[String], count: usize, f: impl FnOnce(rdna::reenc::DescriptorSnapshots<'_>) -> T) -> T {
    let mut buffers = vec![None; count];
    let mut samplers = vec![None; count];
    let mut images = vec![None; count];
    for arg in args {
        if arg.starts_with("--") { continue; }
        let mut fields = arg.splitn(3, ':');
        let kind = fields.next().expect("descriptor kind b/s/t");
        let index: usize = fields.next().expect("resource index").parse().expect("decimal index");
        let values: Vec<u32> = fields.next().expect("descriptor words").split(',')
            .map(|w| u32::from_str_radix(w.trim_start_matches("0x"), 16).expect("hex descriptor word")).collect();
        match kind {
            "b" => buffers[index] = Some(values.try_into().expect("four V# words")),
            "s" => samplers[index] = Some(values.try_into().expect("four S# words")),
            "t" => images[index] = Some(values.try_into().expect("eight T# words")),
            _ => panic!("descriptor kind b/s/t"),
        }
    }
    let flag = |name| args.iter().any(|a| a == name);
    f(rdna::reenc::DescriptorSnapshots {
        buffers: &buffers, samplers: &samplers, images: &images,
        same_border_palette: flag("--same-border-palette"),
        bvh_layout_proved: flag("--bvh-layout"),
        dynamic_vsharp_formats: flag("--dynamic-vsharp-formats"),
        dynamic_image_formats: flag("--dynamic-image-formats"),
    })
}

#[cfg(target_os = "linux")]
fn prepare_gfx12_single_instance_diagnostic(plan: &rdna::reenc::GraphicsPlan<'_>, descriptors: rdna::reenc::Descriptors<'_>) -> Result<rdna::reenc::Prepared, rdna::reenc::Refusal> {
    rdna::reenc::prepare_gfx12_preallocated_single_instance(plan, descriptors, 1, 0, None, &[])
}

#[cfg(target_os = "linux")]
fn prepare_gfx12_instanced_diagnostic(plan: &rdna::reenc::GraphicsPlan<'_>, descriptors: rdna::reenc::Descriptors<'_>) -> Result<rdna::reenc::Prepared, rdna::reenc::Refusal> {
    let proof = rdna::reenc::Gfx12InstanceProof { instance_count: 2, first_instance: 0, start_instance_slot: None, user_data: &[], host_instance_count: 2, host_first_instance: 0, host_es_vgpr_comp_cnt: 1 };
    rdna::reenc::prepare_gfx12_preallocated_instanced(plan, descriptors, proof)
}

fn main() {
    // RDNA_NATIVE_FLOAT=1: for a device whose float instructions are the console's (AMD).
    if std::env::var("RDNA_NATIVE_FLOAT").ok().as_deref() == Some("1") {
        rdna::translate::set_native_f16(true);
        rdna::translate::set_native_float(true);
    }
    let mut files: Vec<String> = std::env::args().skip(1).collect();
    // --translate <capture.txt> <out dir>: translates every shader of a frame
    // capture (stage and register state from the capture) to SPIR-V.
    if files.first().is_some_and(|f| f == "--translate") {
        if files.len() != 3 {
            eprintln!("usage: rdnadis --translate <capture.txt> <out dir>");
            std::process::exit(2);
        }
        std::process::exit(translate_capture(&files[1], &files[2]));
    }
    // --spvdis <file.spv>: SPIR-V disassembly (rspirv).
    if files.first().is_some_and(|f| f == "--spvdis") && files.len() == 2 {
        use rspirv::binary::Disassemble;
        let bytes = std::fs::read(&files[1]).expect("read spv");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let mut loader = rspirv::dr::Loader::new();
        rspirv::binary::parse_words(&words, &mut loader).expect("parse spv");
        println!("{}", loader.module().disassemble());
        return;
    }
    #[cfg(target_os = "linux")]
    if files.first().is_some_and(|f| f == "--native-listing") && (3..=4).contains(&files.len()) {
        let bytes = std::fs::read(&files[1]).expect("read common shader");
        assert_eq!(bytes.len() % 4, 0, "whole instruction words");
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let wave = files[2].parse().expect("wave size 32 or 64");
        let base = files.get(3).map_or(0, |s| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex code address"));
        match rdna::reenc::listing(&words, base, wave) {
            Ok(listing) => print!("{listing}"),
            Err(e) => {
                eprintln!("refused: {}", e.0);
                std::process::exit(1);
            }
        }
        return;
    }
    #[cfg(target_os = "linux")]
    if files.first().is_some_and(|f| matches!(f.as_str(), "--native-prepare-graphics-host" | "--native-prepare-graphics-guest")) && files.len() >= 8 {
        use rdna::reenc::{Descriptors, GraphicsLaunch, GraphicsPlan, GraphicsStage, NativeGfx};
        let mut bytes = std::fs::read(&files[1]).expect("read guest shader");
        if let Some(at) = bytes.windows(4).position(|w| w == b"sl00") { bytes.truncate(at); }
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex value");
        let host = match files[6].as_str() { "gfx11" => NativeGfx::Gfx11, "gfx12" => NativeGfx::Gfx12, _ => panic!("host gfx11 or gfx12") };
        let stage = match files[7].as_str() { "ps" => GraphicsStage::Pixel, "ngg" => GraphicsStage::Primitive, _ => panic!("stage ps or ngg") };
        let launch = GraphicsLaunch { code_base: hex(&files[2]), rsrc1: hex(&files[3]) as u32, rsrc2: hex(&files[4]) as u32, wave: files[5].parse().expect("wave size"), host, stage };
        match GraphicsPlan::new(&words, launch).and_then(|p| {
            let compatible = files[8..].iter().any(|a| a == "--vulkan-sample-a");
            let passthrough = files[8..].iter().any(|a| a == "--gfx12-preallocated-passthrough");
            let single_instance = files[8..].iter().any(|a| a == "--gfx12-preallocated-single-instance");
            let instanced = files[8..].iter().any(|a| a == "--gfx12-preallocated-instanced");
            assert!(u8::from(compatible) + u8::from(passthrough) + u8::from(single_instance) + u8::from(instanced) <= 1, "graphics preparation modes are separate");
            let prepare = if instanced {
                prepare_gfx12_instanced_diagnostic
            } else if single_instance {
                prepare_gfx12_single_instance_diagnostic
            } else if passthrough {
                rdna::reenc::prepare_gfx12_preallocated_passthrough
            } else if compatible {
                rdna::reenc::prepare_graphics_vulkan_compatible
            } else {
                rdna::reenc::prepare_graphics
            };
            if files[0] == "--native-prepare-graphics-host" {
                assert!(files[8..].iter().all(|a| matches!(a.as_str(), "--vulkan-sample-a" | "--gfx12-preallocated-passthrough" | "--gfx12-preallocated-single-instance" | "--gfx12-preallocated-instanced")), "host-patched fixture takes no guest snapshots");
                prepare(&p, Descriptors::HostPatched)
            } else {
                with_native_snapshots(&files[8..], p.resources().resources.len(), |proof| {
                    if let Some(indices) = files[8..].iter().find_map(|a| a.strip_prefix("--host-image-table=")) {
                        let mut resources = vec![false; p.resources().resources.len()];
                        for index in indices.split(',') { resources[index.parse::<usize>().expect("image resource index")] = true; }
                        let ps_system_sgprs = files[8..].iter().find_map(|a| a.strip_prefix("--ps-system-sgprs="))
                            .expect("proved pixel system SGPR count").parse().expect("system SGPR count");
                        let mut writable_resources = vec![false; resources.len()];
                        if let Some(indices) = files[8..].iter().find_map(|a| a.strip_prefix("--host-image-writable=")) {
                            for index in indices.split(',') {
                                writable_resources[index.parse::<usize>().expect("writable image resource index")] = true;
                            }
                        }
                        let table = rdna::reenc::HostImageTableProof { resources: &resources, writable_resources: &writable_resources, ps_system_sgprs };
                        let packed_xy = files[8..].iter().any(|a| a == "--gfx12-packed-xy");
                        let result = if packed_xy && compatible {
                            return Err(rdna::reenc::Refusal("packed XY and Vulkan-compatible sampling are distinct diagnostics".into()));
                        } else if packed_xy {
                            let inputs = rdna::reenc::Gfx12PackedXyInputs { guest_enable: 0x302, guest_addr: 0x302, host_enable: 0x8002, host_addr: 0x8002 };
                            rdna::reenc::prepare_gfx12_packed_xy_host_images(&p, proof, table, inputs)?
                        } else if compatible {
                            rdna::reenc::prepare_graphics_host_images_vulkan_compatible(&p, proof, table)?
                        } else {
                            rdna::reenc::prepare_graphics_host_images(&p, proof, table)?
                        };
                        eprintln!("host image table user slot {} host user SGPRs {} slots {}", result.table_user_sgpr, result.host_user_sgprs, result.table_slots);
                        Ok(result.prepared)
                    } else if files[8..].iter().any(|a| a == "--gfx12-packed-xy") {
                        Err(rdna::reenc::Refusal("packed XY diagnostic requires a host image table".into()))
                    } else {
                        prepare(&p, Descriptors::Guest(proof))
                    }
                })
            }
        }) {
            Ok(prepared) => { eprintln!("decoder {} {:?}", prepared.decoder_id, prepared.stats); print!("{}", prepared.listing); }
            Err(e) => { eprintln!("refused: {}", e.0); std::process::exit(1); }
        }
        return;
    }
    #[cfg(target_os = "linux")]
    if files.first().is_some_and(|f| matches!(f.as_str(), "--native-prepare-host" | "--native-prepare-guest")) && files.len() >= 7 {
        use rdna::reenc::{ComputeLaunch, ComputePlan, ComputeDescriptors, NativeGfx};
        let mut bytes = std::fs::read(&files[1]).expect("read guest shader");
        if let Some(at) = bytes.windows(4).position(|w| w == b"sl00") {
            bytes.truncate(at);
        }
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex value");
        let host = match files[6].as_str() {
            "gfx11" => NativeGfx::Gfx11,
            "gfx12" => NativeGfx::Gfx12,
            _ => panic!("host gfx11 or gfx12"),
        };
        let launch = ComputeLaunch { code_base: hex(&files[2]), rsrc1: hex(&files[3]) as u32, rsrc2: hex(&files[4]) as u32, wave: files[5].parse().expect("wave size"), host };
        let result = ComputePlan::new(&words, launch).and_then(|program| {
            if files[0] == "--native-prepare-host" {
                assert_eq!(files.len(), 7, "host-patched fixture takes no guest snapshots");
                return rdna::reenc::prepare(&program, ComputeDescriptors::HostPatched);
            }
            with_native_snapshots(&files[7..], program.resources().resources.len(), |proof| {
                if let Some(indices) = files[7..].iter().find_map(|a| a.strip_prefix("--host-image-table=")) {
                    let mut resources = vec![false; program.resources().resources.len()];
                    for index in indices.split(',') { resources[index.parse::<usize>().expect("image resource index")] = true; }
                    let mut writable_resources = vec![false; resources.len()];
                    if let Some(indices) = files[7..].iter().find_map(|a| a.strip_prefix("--host-image-writable=")) {
                        for index in indices.split(',') { writable_resources[index.parse::<usize>().expect("writable image resource index")] = true; }
                    }
                    let result = rdna::reenc::prepare_compute_host_images(&program, proof, rdna::reenc::ComputeHostImageTableProof { resources: &resources, writable_resources: &writable_resources })?;
                    eprintln!("compute host image table user slot {} host RSRC2 {:#x} slots {}", result.table_user_sgpr, result.host_rsrc2, result.table_slots);
                    Ok(result.prepared)
                } else {
                    rdna::reenc::prepare(&program, ComputeDescriptors::Guest(proof))
                }
            })
        });
        match result {
            Ok(prepared) => {
                eprintln!("decoder {} {:?}", prepared.decoder_id, prepared.stats);
                print!("{}", prepared.listing);
            }
            Err(e) => {
                eprintln!("refused: {}", e.0);
                std::process::exit(1);
            }
        }
        return;
    }
    // --common <file> <out> [hex address]: the program as the instructions every host generation
    // has (`rdna::reenc::common_subset`), written as little-endian words; the address is where the
    // guest's code was read (for its `s_getpc_b64`). The code ends at the file's `sl00` footer.
    // --common-vsharp <file> <out> <hex address> <pc[:guest format]>... [--reserved=<hex mask>]
    // Plain descriptor uses with the optional format proved by the caller.
    // --common-sampler <file> <out> <hex address> gfx11|gfx12 <pc>... [--reserved=<hex mask>]
    // --common-image <file> <out> <hex address> [gfx11|gfx12] <pc:decimal format[:s]>... [--reserved=MASK]
    // Linear T# conversions (gfx11 default); :s also converts the sampler at that PC.
    // Optional v:pc:decimal_format arguments convert V# uses in the same rewrite.
    if files.first().is_some_and(|f| matches!(f.as_str(), "--common" | "--common-vsharp" | "--common-sampler" | "--common-image")) && files.len() >= 3 {
        // Historical diagnostic invocations use the fixture mode 0xc0. Production code
        // must pass actual PGM_RSRC1.FLOAT_MODE to the library.
        let dynamic_vsharp_formats = files.iter().position(|s| s == "--dynamic-vsharp-formats").map(|i| files.remove(i)).is_some();
        let dynamic_image_formats = files.iter().position(|s| s == "--dynamic-image-formats").map(|i| files.remove(i)).is_some();
        let guest_vgprs = files.iter().position(|s| s.starts_with("--guest-vgprs="))
            .map(|i| files.remove(i).trim_start_matches("--guest-vgprs=").parse().expect("guest VGPR allocation"));
        let guest_wave = files.iter().position(|s| s.starts_with("--guest-wave="))
            .map(|i| files.remove(i).trim_start_matches("--guest-wave=").parse().expect("guest wave size"));
        let float_mode = files.iter().position(|s| s.starts_with("--float-mode="))
            .map(|i| u8::from_str_radix(files.remove(i).trim_start_matches("--float-mode=").trim_start_matches("0x"), 16).expect("hex FLOAT_MODE"))
            .unwrap_or(0xc0);
        let mut bytes = std::fs::read(&files[1]).expect("read shader");
        if let Some(at) = bytes.windows(4).position(|w| w == b"sl00") {
            bytes.truncate(at);
        }
        let mut code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        while code.last() == Some(&0) {
            code.pop();
        }
        let base = files.get(3).and_then(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).ok());
        let opts = rdna::reenc::Opts { code_base: base, float_mode: Some(float_mode), dynamic_vsharp_formats, dynamic_image_formats, guest_vgprs, guest_wave, ..Default::default() };
        let result = if files[0] == "--common-vsharp" {
            let mut shims = Vec::new();
            let mut reserved = 0;
            for arg in files.iter().skip(4) {
                if let Some(mask) = arg.strip_prefix("--reserved=") {
                    reserved = u128::from_str_radix(mask.trim_start_matches("0x"), 16).expect("hex SGPR mask");
                } else {
                    let mut fields = arg.split(':');
                    let pc = fields.next().expect("hex pc");
                    let pc = u32::from_str_radix(pc.trim_start_matches("0x"), 16).expect("hex pc");
                    let guest_format = fields.next().map(|s| {
                        if let Some(hex) = s.strip_prefix("0x") {
                            u8::from_str_radix(hex, 16).expect("hex guest format")
                        } else {
                            s.parse().expect("decimal guest format")
                        }
                    });
                    assert!(fields.next().is_none(), "expected pc[:format]");
                    shims.push(rdna::reenc::VsharpUse { pc, guest_format, scalar_byte_stride: false });
                }
            }
            assert!(!shims.is_empty(), "at least one V# shim PC required");
            rdna::reenc::common_subset_with_vsharp_uses(
                &code, &opts, &shims, reserved,
            )
        } else if files[0] == "--common-sampler" {
            let host = match files[4].as_str() {
                "gfx11" => rdna::reenc::NativeGfx::Gfx11,
                "gfx12" => rdna::reenc::NativeGfx::Gfx12,
                _ => panic!("sampler host must be gfx11 or gfx12"),
            };
            let mut samplers = Vec::new();
            let mut reserved = 0;
            for arg in files.iter().skip(5) {
                if let Some(mask) = arg.strip_prefix("--reserved=") {
                    reserved = u128::from_str_radix(mask.trim_start_matches("0x"), 16).expect("hex SGPR mask");
                } else {
                    let pc = u32::from_str_radix(arg.trim_start_matches("0x"), 16).expect("hex pc");
                    samplers.push(rdna::reenc::SamplerUse { pc, host });
                }
            }
            assert!(!samplers.is_empty(), "at least one S# shim PC required");
            rdna::reenc::common_subset_with_descriptor_uses(
                &code, &opts, &[], &samplers, reserved,
            )
        } else if files[0] == "--common-image" {
            let mut buffers = Vec::new();
            let mut images = Vec::new();
            let mut samplers = Vec::new();
            let mut reserved = 0;
            let (host, start) = match files.get(4).map(String::as_str) {
                Some("gfx11") => (rdna::reenc::NativeGfx::Gfx11, 5),
                Some("gfx12") => (rdna::reenc::NativeGfx::Gfx12, 5),
                _ => (rdna::reenc::NativeGfx::Gfx11, 4),
            };
            for arg in files.iter().skip(start) {
                if let Some(mask) = arg.strip_prefix("--reserved=") {
                    reserved = u128::from_str_radix(mask.trim_start_matches("0x"), 16).expect("hex SGPR mask");
                    continue;
                }
                let buffer = arg.strip_prefix("v:");
                let mut fields = buffer.unwrap_or(arg).split(':');
                let pc = fields.next().expect("hex pc");
                let pc = u32::from_str_radix(pc.trim_start_matches("0x"), 16).expect("hex pc");
                let guest_format = fields.next().expect("guest format").parse().expect("decimal guest format");
                if buffer.is_some() {
                    assert!(fields.next().is_none(), "expected v:pc:format");
                    buffers.push(rdna::reenc::VsharpUse { pc, guest_format: Some(u8::try_from(guest_format).expect("V# format fits in u8")), scalar_byte_stride: false });
                    continue;
                }
                let mut sampler = false;
                let mut guest_pitch_bpe = None;
                for field in fields {
                    if field == "s" && !sampler {
                        sampler = true;
                    } else if let Some(bpe) = field.strip_prefix('p').filter(|_| guest_pitch_bpe.is_none()) {
                        guest_pitch_bpe = Some(bpe.parse().expect("guest pitch texel byte size"));
                    } else {
                        panic!("expected pc:format[:s][:pBPE]");
                    }
                }
                if sampler {
                    samplers.push(rdna::reenc::SamplerUse { pc, host });
                }
                images.push(rdna::reenc::TsharpUse { pc, guest_format, host, guest_pitch_bpe });
            }
            assert!(!images.is_empty(), "at least one T# shim PC required");
            rdna::reenc::common_subset_with_image_uses(
                &code, &opts, &buffers, &samplers, &images, reserved,
            )
        } else {
            rdna::reenc::common_subset_with(&code, &opts)
        };
        match result {
            Ok((out, st)) => {
                let b: Vec<u8> = out.iter().flat_map(|w| w.to_le_bytes()).collect();
                std::fs::write(&files[2], b).expect("write");
                println!("{st:?}");
            }
            Err(e) => {
                eprintln!("refused: {}", e.0);
                std::process::exit(1);
            }
        }
        return;
    }
    // --scratch-sgprs <file> [hex pc...]: scratch mask before each requested instruction
    // (default: descriptor users). Bit N represents general-purpose SGPR N.
    if files.first().is_some_and(|f| f == "--scratch-sgprs") && files.len() >= 2 {
        let mut bytes = std::fs::read(&files[1]).expect("read shader");
        if let Some(at) = bytes.windows(4).position(|w| w == b"sl00") {
            bytes.truncate(at);
        }
        let words: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        let code = rdna::decode_words(&words).expect("decode");
        let pcs: Vec<u32> = if files.len() > 2 {
            files[2..].iter().map(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).expect("hex pc")).collect()
        } else {
            code.iter().filter(|i| matches!(i.enc, rdna::Enc::Mubuf | rdna::Enc::Mtbuf | rdna::Enc::Mimg)
                || i.enc == rdna::Enc::Smem && i.base_name().is_some_and(|name| name.starts_with("s_buffer_")))
                .map(|i| i.pc).collect()
        };
        match rdna::reenc::scratch_sgprs_before(&code, &pcs) {
            Ok(masks) => {
                for pc in pcs {
                    let mask = masks.get(&pc).expect("instruction pc");
                    println!("{pc:#x} {mask:#034x}");
                }
            }
            Err(e) => {
                eprintln!("refused: {}", e.0);
                std::process::exit(1);
            }
        }
        return;
    }
    // --plan <file> [user sgprs] [user base]: resources and scalar loads with provenance
    // (--plan-gpu: with data-only loads read on the GPU, see analysis::analyze_opts).
    // --plan-json: descriptor provenance and scratch masks for native code generation.
    if files.first().is_some_and(|f| f == "--plan" || f == "--plan-gpu" || f == "--plan-json") && files.len() >= 2 {
        let gpu = files[0] == "--plan-gpu";
        let mut bytes = std::fs::read(&files[1]).expect("read shader");
        if files[0] == "--plan-json" {
            if let Some(at) = bytes.windows(4).position(|w| w == b"sl00") {
                bytes.truncate(at);
            }
        }
        let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let insts = if files[0] == "--plan-json" { rdna::decode_words(&code) } else { rdna::decode_program(&code) }.expect("decode");
        let users: u16 = files.get(2).and_then(|x| x.parse().ok()).unwrap_or(32);
        let base: u16 = files.get(3).and_then(|x| x.parse().ok()).unwrap_or(0);
        let plan = rdna::analysis::analyze_opts(&insts, users, base, gpu, false);
        if files[0] == "--plan-json" {
            print_native_plan(&insts, &plan);
            return;
        }
        for (i, r) in plan.resources.iter().enumerate() {
            println!("resource {i}: {:?} read {} written {}", r.kind, r.read, r.written);
            if r.picked {
                println!("    picked by the program: the first record's V# bound");
            }
            if let Some(pc) = r.table {
                println!("    table loaded at {pc:#x}, DIM {}, {}", r.dim, if plan.table_picks.contains_key(&pc) { "entries picked" } else if plan.group_tables.contains_key(&pc) { "an entry a workgroup" } else { "entries from its start" });
            }
            for (k, d) in r.dwords.iter().enumerate() {
                println!("    dword {k}: {d:?}");
            }
        }
        for (i, l) in plan.loads.iter().enumerate() {
            println!("load {i}: {:?} + {:#x} x{}", l.ptr, l.offset, l.dwords);
        }
        let mut uses: Vec<(u32, usize, Option<usize>)> = plan.inst_res.iter().map(|(&pc, &(r, s))| (pc, r, s)).collect();
        uses.sort();
        for (pc, r, s) in uses {
            println!("use {pc:#x}: resource {r}{}", s.map(|x| format!(", sampler {x}")).unwrap_or_default());
        }
        let mut own: Vec<_> = plan.inst_tables.iter().collect();
        own.sort();
        for (pc, load) in own {
            match plan.joined_loads.get(pc) {
                Some(all) => println!("index of {pc:#x}: from whichever of the loads {all:x?} ran"),
                None => println!("index of {pc:#x}: from the load {load:#x}"),
            }
        }
        let mut picks: Vec<_> = plan.table_picks.iter().collect();
        picks.sort_by_key(|p| p.0);
        for (pc, l) in picks {
            println!("table of {pc:#x}: entries picked by {:?} + {:#x}", l.reg, l.at);
        }
        for e in &plan.errors {
            println!("error: {e}");
        }
        return;
    }
    // --masks <file.bin>...: per program, whether it uses LDS and whether a
    // compare mask is read as a value (wave64 / wave32), i.e. whether a
    // single-wave compute dispatch of it runs in wave-mask mode.
    // (RDNA_WAVE32=1: the reads listed are a wave32's.)
    if files.first().is_some_and(|f| f == "--masks") {
        let wide = std::env::var("RDNA_WAVE32").ok().as_deref() != Some("1");
        for f in &files[1..] {
            let bytes = std::fs::read(f).expect("read shader");
            let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(insts) = rdna::decode_program(&code) else {
                println!("{f}: decode failed");
                continue;
            };
            let lds = insts.iter().any(|i| i.enc == rdna::Enc::Ds && !i.ds_gds());
            let at = |pc: u32| insts.iter().find(|i| i.pc == pc).map_or(String::new(), |i| format!("{:?} {:08x}", i.name(), i.w0));
            if let Some(pc) = rdna::wavemask::lane_pattern_at(&insts, wide) {
                println!("    a pattern of lanes at {pc:#x}: {}", at(pc));
            }
            println!("    EXEC computed with: {}", rdna::wavemask::lane_arith_exec(&insts));
            let mut pcs: Vec<u32> = rdna::wavemask::mask_value_writes(&insts, wide).into_iter().collect();
            pcs.sort();
            let pcs: Vec<String> = pcs.iter().map(|p| format!("{p:#x}")).collect();
            println!("{f}: lds {lds} mask values {} / {} [{}]", rdna::wavemask::reads_mask_values(&insts, true), rdna::wavemask::reads_mask_values(&insts, false), pcs.join(" "));
            // Lane reads (v_readlane, v_readfirstlane) in blocks whose
            // invocations may diverge: outside lockstep a wave64 reads only its
            // 32-lane subgroup there.
            let u = rdna::uniform::analyze(&insts);
            let div: Vec<String> = insts.iter().filter(|i| matches!(i.base_name(), Some("v_readlane_b32" | "v_readfirstlane_b32")) && !u.is_uniform(i.pc)).map(|i| format!("{:#x}", i.pc)).collect();
            println!("    divergent lane reads {} [{}]", div.len(), div.join(" "));
            let xl: Vec<String> = insts.iter().filter(|i| rdna::cross_lane(i) && !u.is_uniform(i.pc)).map(|i| format!("{:#x}", i.pc)).collect();
            println!("    divergent cross-lane operations {} [{}]", xl.len(), xl.iter().take(8).cloned().collect::<Vec<_>>().join(" "));
            let kept: Vec<String> = rdna::translate::divergent_lane_ops(&insts).iter().map(|p| format!("{p:#x}")).collect();
            println!("    of them keeping a single wave in lockstep {} [{}]", kept.len(), kept.iter().take(8).cloned().collect::<Vec<_>>().join(" "));
            let ww = rdna::translate::whole_wave_pcs(&insts);
            let ww: Vec<String> = rdna::translate::divergent_lane_ops(&insts).iter().filter(|p| ww.contains(p)).map(|p| format!("{p:#x}")).collect();
            println!("    of them in whole-wave code {} [{}]", ww.len(), ww.iter().cloned().collect::<Vec<_>>().join(" "));
            // Where each such mask is read whole (the first read in address order).
            for (w, r) in rdna::wavemask::mask_value_reads(&insts, wide) {
                let show = |pc: u32| insts.iter().find(|i| i.pc == pc).map(|i| format!("{pc:#x} {}", rdna::disasm(i))).unwrap_or_default();
                println!("    {} -> {}", show(w), r.map(show).unwrap_or_else(|| "(not found in address order)".into()));
            }
        }
        return;
    }
    // --wavered <file.bin>...: whole-wave reductions found (as wave64, then wave32) and the sections refused,
    // with the instruction and reason (`wavered::refusals`).
    if files.first().is_some_and(|f| f == "--wavered") {
        for f in &files[1..] {
            let bytes = std::fs::read(f).expect("read shader");
            let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(insts) = rdna::decode_program(&code) else {
                println!("{f}: decode failed");
                continue;
            };
            for (wave64, s) in [true, false].into_iter().flat_map(|w| rdna::wavered::find(&insts, w).into_iter().map(move |s| (w, s))) {
                println!("{f}: wave{} section {:#x}..{:#x} {:?} input v{} -> s{} (partials dead: {})", if wave64 { 64 } else { 32 }, insts[s.widen].pc, insts[s.result].pc, s.op, s.input_vgpr, s.dst, rdna::wavered::partials_dead(&insts, &s));
            }
            for (wave64, (w, at, why)) in [true, false].into_iter().flat_map(|w| rdna::wavered::refusals(&insts, w).into_iter().map(move |r| (w, r))) {
                println!("{f}: wave{} refused {w:#x} at {at:#x}: {why}", if wave64 { 64 } else { 32 });
            }
        }
        return;
    }
    // --analyze: descriptor/scalar-load provenance per file (32 user SGPRs assumed).
    let analyze = files.first().is_some_and(|f| f == "--analyze");
    if analyze {
        files.remove(0);
        let (mut ok, mut bad) = (0, 0);
        for f in &files {
            let bytes = std::fs::read(f).expect("read shader");
            let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let Ok(insts) = rdna::decode_program(&code) else { continue };
            let plan = rdna::analysis::analyze(&insts, 32, 0);
            if plan.errors.is_empty() {
                ok += 1;
            } else {
                bad += 1;
                println!("{f}: {} resource(s), {} load(s), errors:", plan.resources.len(), plan.loads.len());
                for e in plan.errors.iter().take(4) {
                    println!("    {e}");
                }
            }
        }
        println!("{ok} shader(s) fully resolved, {bad} with unresolved descriptors or loads");
        return;
    }
    if files.is_empty() {
        eprintln!("usage: rdnadis <file.bin>...");
        std::process::exit(2);
    }
    let single = files.len() == 1;
    let mut mix: BTreeMap<String, u64> = BTreeMap::new();
    let mut unknown: BTreeMap<String, u64> = BTreeMap::new();
    let mut failed = 0;
    for f in &files {
        let bytes = std::fs::read(f).expect("read shader");
        let code: Vec<u32> = bytes.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        match rdna::decode_program(&code) {
            Ok(insts) => {
                for i in &insts {
                    match i.name() {
                        Some(n) => *mix.entry(n.to_string()).or_default() += 1,
                        None => *unknown.entry(format!("{:?} op {:#x} ({:#010x})", i.enc, i.op, i.w0)).or_default() += 1,
                    }
                    if single {
                        println!("{}", rdna::disasm(i));
                    }
                }
            }
            Err(e) => {
                failed += 1;
                eprintln!("{f}: {}", e.0);
            }
        }
    }
    if !single {
        println!("{} file(s), {failed} failed to decode", files.len());
        println!("unknown opcodes:");
        for (k, v) in &unknown {
            println!("  {v:6}  {k}");
        }
        println!("instruction mix ({} distinct):", mix.len());
        let mut v: Vec<_> = mix.into_iter().collect();
        v.sort_by(|a, b| b.1.cmp(&a.1));
        for (k, n) in v {
            println!("  {n:6}  {k}");
        }
    }
}

/// Translates every shader of a capture; returns the process exit code.
fn translate_capture(capture: &str, out_dir: &str) -> i32 {
    let items = match rdna::capture::translate_all(capture) {
        Ok(i) => i,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let _ = std::fs::create_dir_all(out_dir);
    let (mut ok, mut failed) = (0, 0);
    let mut warn_kinds: BTreeMap<String, u32> = BTreeMap::new();
    for it in &items {
        match &it.out {
            Ok(out) => {
                ok += 1;
                let bytes: Vec<u8> = out.spirv.iter().flat_map(|w| w.to_le_bytes()).collect();
                let _ = std::fs::write(std::path::Path::new(out_dir).join(format!("{:012x}.spv", it.addr)), bytes);
                if it.stage == rdna::translate::Stage::Vertex {
                    // The rect-list expansion stage for this vertex shader's outputs.
                    let gs: Vec<u8> = rdna::translate::gs::rect_list_gs(out.param_mask, out.param_mask).iter().flat_map(|w| w.to_le_bytes()).collect();
                    let _ = std::fs::write(std::path::Path::new(out_dir).join(format!("{:012x}-rect-gs.spv", it.addr)), gs);
                }
                for w in &out.warnings {
                    // Group warnings by message (without the pc prefix).
                    let k = match w.split_once(": ") {
                        Some((a, b)) if a.starts_with("0x") => b.to_string(),
                        _ => w.clone(),
                    };
                    *warn_kinds.entry(k).or_default() += 1;
                }
                let model = if out.sg_waves { ", wave-mask mode per subgroup" } else if out.wave_masks { ", wave-mask mode" } else if out.lockstep { ", lockstep" } else { "" };
                let sg = if out.sg_appends > 0 { format!(", {} append(s) per subgroup", out.sg_appends) } else { String::new() };
                let ka = if out.known_active > 0 { format!(", {} instruction(s) known active", out.known_active) } else { String::new() };
                println!("{:#x} {:?}: {} words, {} binding(s), {} warning(s){model}{sg}{ka}", it.addr, it.stage, out.spirv.len(), out.bindings.len(), out.warnings.len());
                for w in &out.warnings {
                    println!("    {w}");
                }
            }
            Err(e) => {
                failed += 1;
                println!("{:#x} {:?}: FAILED {e}", it.addr, it.stage);
            }
        }
    }
    println!("{ok} translated, {failed} failed");
    if !warn_kinds.is_empty() {
        println!("warnings:");
        for (k, n) in &warn_kinds {
            println!("  {n:4}  {k}");
        }
    }
    if failed > 0 { 1 } else { 0 }
}
