//! Native mesh and fragment entry points using the compute instruction emitter.
use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Graphics {
    pub gs_user_sgprs: u16,
    pub gs_wave64: bool,
    pub mesh_threads: u32,
    pub ps_user_sgprs: u16,
    pub ps_wave64: bool,
    pub gs_lds_bytes: u32,
    pub ps_input_addr: u32,
    pub ps_input_ena: u32,
    pub ps_inputs: Vec<u32>,
    pub color_formats: [u8; 8],
    pub color_classes: [u8; 8],
    pub color_permutations: [[u8; 4]; 8],
    pub depth_export: bool,
    pub flip_x: bool,
    pub flip_y: bool,
    pub gl_depth: bool,
    pub screen_position: bool,
    pub raw_xy: bool,
    pub raw_z: bool,
}

fn feature(name: &str) -> Unsupported {
    Unsupported {
        feature: name.into(),
        pc: None,
    }
}

const ACTIVE: &str = "(enabled && ((s[126+lane/32]>>(lane%32))&1u))";

pub struct GraphicsMsl {
    pub source: String,
    pub mesh_images: Vec<ImageBinding>,
    pub fragment_images: Vec<ImageBinding>,
}

fn uniform_scalar(reg: u16) -> bool {
    reg < 102 || reg == 125 || (128..=255).contains(&reg) && !matches!(reg, 251 | 252 | 253)
}

pub fn translate_graphics(
    gs: &[u32],
    ps: &[u32],
    spec: &Graphics,
) -> Result<GraphicsMsl, Unsupported> {
    if spec.gs_user_sgprs > 32 || spec.ps_user_sgprs > 32 || spec.gs_lds_bytes > 32768 {
        return Err(feature("graphics register allocation"));
    }
    if spec.ps_input_ena & ((1 << 3) | (1 << 7) | (1 << 15)) != 0 {
        return Err(feature(
            "pixel pull-model, line stipple or fixed-point position input",
        ));
    }
    let gs = rdna::decode_program(gs).map_err(|e| feature(&e.0))?;
    let ps = rdna::decode_program(ps).map_err(|e| feature(&e.0))?;
    // Metal fragment work has no threadgroup shared memory. A straight-line
    // lane-local wave64 PS can execute as independent SIMD groups, since its
    // only observable results belong to its individual fragments. Any shader
    // observing wave-wide scalar masks, lane IDs or cross-lane data needs a
    // different lowering.
    if spec.ps_wave64 {
        // VCC can be allocated as ordinary scalar storage. Track only
        // uniform values established by scalar loads. A vector instruction
        // may replace them with a wave mask, so invalidate conservatively.
        let mut uniform_vcc = [false; 2];
        for i in &ps {
            let name = i.base_name().unwrap_or("");
            let lane_local = match i.enc {
                Enc::Sopp => matches!(
                    name,
                    "s_endpgm"
                        | "s_endpgm_saved"
                        | "s_waitcnt"
                        | "s_inst_prefetch"
                        | "s_nop"
                        | "s_clause"
                        | "s_code_end"
                ),
                Enc::Sop1 => {
                    (i.sdst() < 100 || (name == "s_mov_b32" && i.sdst() == 124))
                        && (uniform_scalar(i.ssrc0())
                            || (name == "s_mov_b32"
                                && matches!(i.ssrc0(), 106..=107)
                                && uniform_vcc[(i.ssrc0() - 106) as usize])
                            || (name == "s_mov_b64"
                                && i.ssrc0() == 106
                                && uniform_vcc.iter().all(|&v| v)))
                }
                Enc::Sop2 => {
                    i.sdst() < 100 && uniform_scalar(i.ssrc0()) && uniform_scalar(i.ssrc1())
                }
                Enc::Sopc => uniform_scalar(i.ssrc0()) && uniform_scalar(i.ssrc1()),
                Enc::Sopk => i.sdst() < 100,
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc => {
                    ![
                        "lane",
                        "mbcnt",
                        "ballot",
                        "permlane",
                        "readfirst",
                        "cndmask",
                    ]
                    .iter()
                    .any(|s| name.contains(s))
                        && match i.ext {
                            Ext::None => true,
                            Ext::Dpp16(d) => (d >> 8) & 511 <= 255,
                            _ => false,
                        }
                        && (0..match i.enc {
                            Enc::Vop1 => 1,
                            Enc::Vop2 | Enc::Vopc => 2,
                            _ => 3,
                        })
                            .all(|k| !matches!(i.src(k), 106 | 107 | 126 | 127 | 251 | 252 | 253))
                }
                Enc::Exp | Enc::Vintrp => true,
                Enc::Mubuf | Enc::Mtbuf => i.buf_srsrc() < 100 && uniform_scalar(i.buf_soffset()),
                Enc::Mimg => i.mimg_srsrc() < 96 && i.mimg_ssamp() < 100,
                Enc::Smem => {
                    let count = match name.rsplit_once("dword").map(|(_, s)| s) {
                        Some("") => 1,
                        Some("x2") => 2,
                        Some("x4") => 4,
                        Some("x8") => 8,
                        Some("x16") => 16,
                        _ => 0,
                    };
                    let dest = i.sdst();
                    let ordinary = count != 0 && dest + count <= 102;
                    let vcc = count != 0 && dest >= 106 && dest + count <= 108;
                    if (i.smem_sbase() < 100
                        || (i.smem_sbase() == 106 && uniform_vcc.iter().all(|&v| v)))
                        && uniform_scalar(i.smem_soffset())
                        && (ordinary || vcc)
                    {
                        if vcc {
                            for reg in dest..dest + count {
                                uniform_vcc[(reg - 106) as usize] = true;
                            }
                        }
                        true
                    } else {
                        false
                    }
                }
                _ => false,
            };
            if matches!(
                i.enc,
                Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p | Enc::Vopc
            ) {
                uniform_vcc.fill(false);
            }
            if !lane_local {
                return Err(Unsupported {
                    feature: format!("wave64 pixel shader: {name}"),
                    pc: Some(i.pc),
                });
            }
        }
    }
    if spec.color_formats.iter().any(|&format| format > 9) {
        return Err(feature("reserved color export format"));
    }
    if spec.ps_inputs.len() > 32 || spec.color_permutations.iter().flatten().any(|&c| c > 3) {
        return Err(feature("graphics input/output layout"));
    }
    let mut linear = [false; 32];
    let mut perspective = [false; 32];
    let mut linear_pcs = Vec::new();
    // Track direct moves of the input barycentrics. Different input slots can
    // refer to the same PARAM; identify interpolation by input slot and PC.
    let mut origin = [None; 256];
    let mut vg = 0;
    for bit in 0..16 {
        if spec.ps_input_addr & (1 << bit) == 0 {
            continue;
        }
        let count = match bit {
            0..=2 | 4..=6 => 2,
            3 => 3,
            _ => 1,
        };
        for _ in 0..count {
            origin[vg] = Some(bit);
            vg += 1;
        }
    }
    for i in &ps {
        let name = i.base_name().unwrap_or("");
        match i.enc {
            Enc::Vintrp => {
                let attr = i.intrp_attr() as usize;
                let input = *spec.ps_inputs.get(attr).ok_or_else(|| unsupported(i))?;
                let flat = input & 1024 != 0;
                if name.contains("mov") && input & 32 == 0 && (!flat || i.intrp_vsrc() & 3 != 2) {
                    return Err(feature("per-vertex interpolation MOV"));
                }
                if !flat && input & 32 == 0 {
                    let is_linear = match origin[i.intrp_vsrc() as usize] {
                        Some(4..=6) => true,
                        Some(0..=2) => false,
                        _ if spec.ps_input_addr & 0x70 != 0 && spec.ps_input_addr & 7 == 0 => true,
                        _ if spec.ps_input_addr & 0x70 == 0 => false,
                        _ => return Err(feature("custom barycentric interpolation")),
                    };
                    linear[attr] |= is_linear;
                    perspective[attr] |= !is_linear;
                    if is_linear {
                        linear_pcs.push(i.pc);
                    }
                }
                origin[i.vdst() as usize] = None;
            }
            Enc::Vop1 if name == "v_mov_b32" && i.src(0) >= 256 => {
                origin[i.vdst() as usize] = origin[(i.src(0) - 256) as usize];
            }
            Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vop3p
                if !name.starts_with("v_cmp")
                    && !name.starts_with("v_readlane")
                    && !name.starts_with("v_readfirstlane") =>
            {
                let d = i.vdst() as usize;
                origin[d] = None;
                if name.contains("64") && d < 255 {
                    origin[d + 1] = None;
                }
            }
            Enc::Ds
            | Enc::Mubuf
            | Enc::Mtbuf
            | Enc::Mimg
            | Enc::Flat
            | Enc::Global
            | Enc::Scratch => {
                let d = i.vdst() as usize;
                origin[d..(d + 5).min(256)].fill(None);
            }
            _ => {}
        }
    }
    let mixed: [bool; 32] = std::array::from_fn(|i| linear[i] && perspective[i]);
    let mut source = String::from(PRELUDE);
    let mesh_images = image::bindings_with_base(&gs, spec.gs_user_sgprs, 8)?;
    let fragment_images = image::bindings_with_base(&ps, spec.ps_user_sgprs, 0)?;
    image::declare_named(&mut source, &mesh_images, "MeshImages");
    image::declare_named(&mut source, &fragment_images, "FragmentImages");
    let vertex_start = source.len();
    source.push_str("struct Vertex { float4 position [[position]];\n");
    for (i, &input) in spec.ps_inputs.iter().enumerate() {
        if input & 32 != 0 {
            continue;
        }
        let mode = if input & 1024 != 0 {
            "flat"
        } else if !mixed[i]
            && (linear[i] || (spec.ps_input_addr & 0x70 != 0 && spec.ps_input_addr & 7 == 0))
        {
            "center_no_perspective"
        } else {
            "center_perspective"
        };
        writeln!(source, "float4 a{i} [[user(locn{i}), {mode}]];").unwrap();
        if mixed[i] {
            writeln!(
                source,
                "float4 al{i} [[user(locn{}), center_no_perspective]];",
                32 + i
            )
            .unwrap();
        }
    }
    let frag_decl = source[vertex_start..].replace("struct Vertex", "struct FragmentIn");
    source.push_str("};\n");
    source.push_str(&frag_decl);
    if spec.ps_input_addr & 7 != 0 {
        source.push_str("float3 bary_p [[barycentric_coord, center_perspective]];\n");
    }
    let mixed_bary = spec.ps_input_addr & 7 != 0 && spec.ps_input_addr & 0x70 != 0;
    if mixed_bary {
        source.push_str("float3 clip_w [[user(locn64), flat]];\n");
    } else if spec.ps_input_addr & 0x70 != 0 {
        source.push_str("float3 bary_l [[barycentric_coord, center_no_perspective]];\n");
    }
    source.push_str("};\nstruct Primitive { ");
    if mixed_bary {
        source.push_str("float3 clip_w [[user(locn64)]];");
    }
    source.push_str(" };\nstruct Pixel {\n");
    for (i, &format) in spec.color_formats.iter().enumerate() {
        if format != 0 {
            let ty = match spec.color_classes[i] {
                1 => "uint4",
                2 => "int4",
                _ => "float4",
            };
            writeln!(source, "{ty} c{i} [[color({i})]];").unwrap();
        }
    }
    if spec.depth_export {
        source.push_str("float depth [[depth(any)]];\n");
    }
    source.push_str("};\n");
    let wave = if spec.gs_wave64 { 64 } else { 32 };
    if spec.mesh_threads == 0 || spec.mesh_threads > 256 || spec.mesh_threads % wave != 0 {
        return Err(feature("NGG subgroup size"));
    }

    source.push_str(r#"
struct DrawArgs { uint count, group_size, topology, index_size; ulong index_address; uint base_vertex; };
[[mesh]] void rdna_mesh(mesh<Vertex, Primitive, MESH_THREADS, MESH_THREADS, topology::triangle> out,
 constant uint* user [[buffer(2)]], constant RegionTable* regions [[buffer(3)]],
 MESH_IMAGES constant DrawArgs& draw [[buffer(6)]], uint tid [[thread_index_in_threadgroup]],
 uint3 group [[threadgroup_position_in_grid]]) {
 uint lane=tid%MESH_WAVE; uint s[128]={0}, v[256]={0}; bool scc=false; bool enabled=true;
 uint first=group.x*draw.group_size;
 if(draw.topology==6) first=group.x*(draw.group_size-2);
 uint n=min(draw.group_size,draw.count-first);
 uint np=draw.topology==4?n/3:(n>=3?n-2:0);
 s[2]=(n<<12)|(np<<22);
 uint wave_id=tid/MESH_WAVE, wave_base=wave_id*MESH_WAVE;
 uint es=wave_base<n?min(n-wave_base,uint(MESH_WAVE)):0;
 uint gs=wave_base<np?min(np-wave_base,uint(MESH_WAVE)):0;
 s[3]=es|(gs<<8)|(wave_id<<24)|((MESH_THREADS/MESH_WAVE)<<28);
 s[126]=~0u;
 if(MESH_WAVE==64) s[127]=~0u;
 uint index=first+tid;
 if(draw.index_size && tid<n) {
  device uchar* p=resolve(regions,draw.index_address+ulong(index)*draw.index_size,draw.index_size);
  index=0; if(p) for(uint k=0;k<draw.index_size;k++) index|=uint(p[k])<<(k*8);
 }
 v[5]=index+draw.base_vertex; v[8]=group.y;
 uint start=draw.topology==4?tid*3:tid;
 uint a=start, b=start+1;
 if(draw.topology==6 && ((first+tid)&1)) {uint t=a;a=b;b=t;}
 v[0]=a|(b<<10)|((start+2)<<20);
 v[1]=0;
 v[2]=tid;
 Vertex vert={}; vert.position=float4(0,0,0,1);
 uint prim=0x80000000u;
 threadgroup atomic_uint alloc;
 if(tid==0) atomic_store_explicit(&alloc,0u,memory_order_relaxed);
"#);
    writeln!(source, "for(uint j=0;j<{};j++) s[8+j]=user[j]; threadgroup uchar lds[{}]; for(uint j=tid;j<{};j+=MESH_THREADS) lds[j]=0; threadgroup_barrier(mem_flags::mem_threadgroup);",spec.gs_user_sgprs,spec.gs_lds_bytes.max(4),spec.gs_lds_bytes.max(4)).unwrap();
    let allocation = gs
        .iter()
        .any(|i| i.base_name() == Some("s_sendmsg") && i.simm16() & 15 == 9);
    let primitive_export = gs.iter().any(|i| i.enc == Enc::Exp && i.exp_target() == 20);
    if spec.gs_wave64 {
        source.push_str("threadgroup uint exchange[MESH_THREADS];\n");
    }
    if !allocation && !primitive_export {
        if spec.gs_wave64 {
            source.push_str("ulong input_mask=wave_ballot(tid<n,exchange,tid); s[126]=uint(input_mask); s[127]=uint(input_mask>>32);\n");
        } else {
            source.push_str("s[126]=ballot(tid<n);\n");
        }
    }
    emit_program(
        &mut source,
        &gs,
        spec,
        true,
        &mesh_images,
        &mixed,
        &linear_pcs,
    )?;
    if allocation {
        source.push_str("threadgroup_barrier(mem_flags::mem_threadgroup); uint allocation=atomic_load_explicit(&alloc,memory_order_relaxed); uint nv=allocation&4095u; np=(allocation>>12)&2047u; if(!nv || nv>MESH_THREADS || np>MESH_THREADS) {nv=0;np=0;}\n");
    } else {
        source.push_str("uint nv=n;\n");
    }
    if !primitive_export {
        source.push_str("if(tid<np) { uint a=draw.topology==4?tid*3:tid; uint b=a+1; if(draw.topology==6 && ((first+tid)&1)) {uint t=a;a=b;b=t;} prim=a|(b<<10)|((start+2)<<20); }\n");
    }
    if spec.screen_position {
        if spec.raw_xy {
            source.push_str("vert.position.xy=(vert.position.xy/8192.0f-1.0f)*vert.position.w;\n");
        } else {
            source.push_str("vert.position.xy=vert.position.xy/8192.0f-vert.position.w;\n");
        }
    }
    if spec.raw_z {
        source.push_str("vert.position.z*=vert.position.w;\n");
    }
    source.push_str("if(!all(isfinite(vert.position))) vert.position=float4(0,0,-1,1);\n");
    if spec.flip_x {
        source.push_str("vert.position.x=-vert.position.x;\n");
    }
    if spec.flip_y {
        source.push_str("vert.position.y=-vert.position.y;\n");
    }
    if spec.gl_depth {
        source.push_str("vert.position.z=(vert.position.z+vert.position.w)*0.5f;\n");
    }
    if mixed_bary {
        source.push_str("threadgroup float vertex_w[MESH_THREADS]; vertex_w[tid]=vert.position.w; threadgroup_barrier(mem_flags::mem_threadgroup);\n");
    }
    source.push_str("if(tid<nv) out.set_vertex(tid,vert); if(tid==0) out.set_primitive_count(np); if(tid<np) { uint3 ix=uint3(prim&511,(prim>>10)&511,(prim>>20)&511); if((prim>>31)||any(ix>=nv)) ix=uint3(0); for(uint k=0;k<3;k++) out.set_index(tid*3+k,ix[k]);");
    if mixed_bary {
        source.push_str("Primitive p; p.clip_w=float3(vertex_w[ix.x],vertex_w[ix.y],vertex_w[ix.z]); out.set_primitive(tid,p);");
    }
    source.push_str("} }\n");
    if !ps.is_empty() {
        let has_output = spec.depth_export || spec.color_formats.iter().any(|&f| f != 0);
        let result = if has_output { "Pixel" } else { "void" };
        source.push_str("fragment PIXEL_RESULT rdna_fragment(FragmentIn input [[stage_in]], bool front [[front_facing]], constant uint* user [[buffer(2)]], constant RegionTable* regions [[buffer(3)]], FRAGMENT_IMAGES uint lane [[thread_index_in_simdgroup]]) { uint s[128]={0}, v[256]={0}; bool scc=false; bool enabled=true; s[126]=ballot(true); Pixel pixel={};\n");
        writeln!(
            source,
            "for(uint j=0;j<{};j++) s[j]=user[j];",
            spec.ps_user_sgprs
        )
        .unwrap();
        if mixed_bary {
            source.push_str("float3 linear_bary=input.bary_p*input.clip_w; linear_bary/=dot(linear_bary,float3(1.0f));\n");
        }
        let mut vg = 0;
        for bit in 0..16 {
            if spec.ps_input_addr & (1 << bit) == 0 {
                continue;
            }
            if spec.ps_input_ena & (1 << bit) == 0 {
                vg += match bit {
                    0..=2 | 4..=6 => 2,
                    3 => 3,
                    _ => 1,
                };
                continue;
            }
            match bit {
                0..=2 | 4..=6 => {
                    let bary = if bit < 3 {
                        "input.bary_p"
                    } else if mixed_bary {
                        "linear_bary"
                    } else {
                        "input.bary_l"
                    };
                    writeln!(
                        source,
                        "v[{vg}]=as_type<uint>({bary}.y); v[{}]=as_type<uint>({bary}.z);",
                        vg + 1
                    )
                    .unwrap();
                    vg += 2;
                }
                3 => vg += 3,
                8..=11 => {
                    let c = ["x", "y", "z", "w"][bit - 8];
                    let val = if bit == 11 {
                        "1.0f/input.position.w".into()
                    } else {
                        format!("input.position.{c}")
                    };
                    writeln!(source, "v[{vg}]=as_type<uint>({val});").unwrap();
                    vg += 1;
                }
                12 => {
                    writeln!(source, "v[{vg}]=as_type<uint>(front?1.0f:-1.0f);").unwrap();
                    vg += 1;
                }
                14 => {
                    writeln!(source, "v[{vg}]=1;").unwrap();
                    vg += 1;
                }
                _ => vg += 1,
            }
        }
        emit_program(
            &mut source,
            &ps,
            spec,
            false,
            &fragment_images,
            &mixed,
            &linear_pcs,
        )?;
        for (i, perm) in spec.color_permutations.iter().enumerate() {
            if spec.color_formats[i] != 0 && *perm != [0, 1, 2, 3] {
                let swizzle: String = perm
                    .iter()
                    .map(|&k| ['x', 'y', 'z', 'w'][k as usize])
                    .collect();
                writeln!(source, "pixel.c{i}=pixel.c{i}.{swizzle};").unwrap();
            }
        }
        source.push_str(if has_output {
            "return pixel; }\n"
        } else {
            "return; }\n"
        });
        source = source.replace("PIXEL_RESULT", result);
    } else {
        source.push_str("fragment void rdna_fragment() {}\n");
    }
    let source = source
        .replace("MESH_WAVE", &wave.to_string())
        .replace("MESH_THREADS", &spec.mesh_threads.to_string())
        .replace(
            "MESH_IMAGES",
            if mesh_images.is_empty() {
                ""
            } else {
                "constant MeshImages& images [[buffer(5)]],"
            },
        )
        .replace(
            "FRAGMENT_IMAGES",
            if fragment_images.is_empty() {
                ""
            } else {
                "constant FragmentImages& images [[buffer(5)]],"
            },
        );
    Ok(GraphicsMsl {
        source,
        mesh_images,
        fragment_images,
    })
}

fn emit_program(
    source: &mut String,
    program: &[Inst],
    spec: &Graphics,
    mesh: bool,
    images: &[ImageBinding],
    mixed: &[bool; 32],
    linear_pcs: &[u32],
) -> Result<(), Unsupported> {
    let shared_pc = mesh && spec.mesh_threads > if spec.gs_wave64 { 64 } else { 32 };
    if shared_pc {
        source.push_str("threadgroup uint wave_pcs[MESH_THREADS/MESH_WAVE]; uint pc=0; while(true) { if(lane==0) wave_pcs[tid/MESH_WAVE]=pc; threadgroup_barrier(mem_flags::mem_threadgroup); uint step=~0u; for(uint j=0;j<MESH_THREADS/MESH_WAVE;j++) step=min(step,wave_pcs[j]); threadgroup_barrier(mem_flags::mem_threadgroup); if(step==~0u) break; enabled=pc==step; switch(step) {\n");
    } else {
        source.push_str("uint pc=0; while(pc!=~0u) { switch(pc) {\n");
    }
    for i in program {
        writeln!(
            source,
            "case {}: {{ if(enabled) pc={}u;",
            i.pc,
            i.pc + 4 * i.len as u32
        )
        .unwrap();
        let name = i.base_name().unwrap_or("");
        let mut body = match i.enc {
            Enc::Exp => export(i, spec, mesh, mixed)?,
            Enc::Vintrp if !mesh => {
                let attr = i.intrp_attr() as usize;
                let chan = i.intrp_chan() as usize;
                let &input = spec.ps_inputs.get(attr).ok_or_else(|| unsupported(i))?;
                let val = if input & 32 != 0 {
                    let d = (input >> 8) & 3;
                    if (chan == 3 && d & 1 != 0) || (chan != 3 && d & 2 != 0) {
                        "1.0f".into()
                    } else {
                        "0.0f".into()
                    }
                } else if mixed[attr] && linear_pcs.contains(&i.pc) {
                    format!("input.al{attr}[{chan}]")
                } else {
                    format!("input.a{attr}[{chan}]")
                };
                format!("if({ACTIVE}) v[{}]=as_type<uint>({val});", i.vdst())
            }
            Enc::Sopp if name.starts_with("s_endpgm") => "pc=~0u;".into(),
            Enc::Sopp if mesh && name == "s_sendmsg" && i.simm16() & 15 == 9 => {
                "if(enabled && lane==0) atomic_store_explicit(&alloc,s[124],memory_order_relaxed);"
                    .into()
            }
            Enc::Sopp if !mesh && name == "s_barrier" => return Err(unsupported(i)),
            Enc::Ds if !mesh => return Err(unsupported(i)),
            Enc::Scratch => return Err(unsupported(i)),
            Enc::Mimg => image::emit_stage(
                i,
                images
                    .iter()
                    .position(|b| b.pc == i.pc)
                    .ok_or_else(|| unsupported(i))?,
                !mesh,
            )?,
            _ => instruction(i, spec.gs_lds_bytes.max(4), mesh && spec.gs_wave64, false)?,
        };
        if !mesh && matches!(i.ext,Ext::Dpp16(ext) if (ext>>8)&511<=255) {
            body = body
                .replace("simd_shuffle(", "quad_shuffle(")
                .replace("ushort(from)", "ushort(from&3u)");
        }
        if body.contains("invalid_operand_") {
            return Err(unsupported(i));
        }
        let collective = body.contains("wave_ballot(")
            || body.contains("wave_read(")
            || body.contains("threadgroup_barrier(");
        if shared_pc && !collective {
            writeln!(source, "if(enabled) {{ {body} }}").unwrap();
        } else {
            source.push_str(&body);
        }
        source.push_str("\nbreak; }\n");
    }
    source.push_str("default: if(enabled) pc=~0u; break; } }\n");
    Ok(())
}

fn export(
    i: &Inst,
    spec: &Graphics,
    mesh: bool,
    mixed: &[bool; 32],
) -> Result<String, Unsupported> {
    let t = i.exp_target();
    let mut body = String::new();
    if !mesh && i.exp_vm() {
        writeln!(body, "if(!{ACTIVE}) discard_fragment();").unwrap();
    }
    if t == 9 || (!mesh && t < 8 && spec.color_formats[t as usize] == 0) {
        return Ok(body);
    }
    if mesh && t == 20 {
        writeln!(body, "if({ACTIVE}) prim=v[{}];", i.exp_src(0)).unwrap();
        return Ok(body);
    }
    let names: Vec<String> = if mesh && t == 12 {
        vec!["vert.position".into()]
    } else if mesh && (32..64).contains(&t) {
        spec.ps_inputs
            .iter()
            .enumerate()
            .filter(|(_, c)| **c & 63 == t - 32)
            .flat_map(|(k, _)| {
                let mut fields = vec![format!("vert.a{k}")];
                if mixed[k] {
                    fields.push(format!("vert.al{k}"));
                }
                fields
            })
            .collect()
    } else if !mesh && t < 8 && spec.color_formats[t as usize] != 0 {
        vec![format!("pixel.c{t}")]
    } else if !mesh && t == 8 && spec.depth_export && i.exp_en() == 1 {
        writeln!(
            body,
            "if({ACTIVE}) pixel.depth=as_type<float>(v[{}]);",
            i.exp_src(0)
        )
        .unwrap();
        return Ok(body);
    } else {
        return Err(unsupported(i));
    };
    if i.exp_compr() {
        if mesh {
            return Err(unsupported(i));
        }
        let format = spec.color_formats[t as usize];
        for name in names {
            for k in 0..2 {
                if i.exp_en() & (3 << (2 * k)) == 0 {
                    continue;
                }
                let reg = i.exp_src(k);
                let unpack = match format {
                    4 => format!("float2(as_type<half2>(v[{reg}]))"),
                    5 => format!("float2(v[{reg}]&65535u,v[{reg}]>>16)/65535.0f"),
                    6 => format!("max(float2(-1.0f),float2(as_type<short2>(v[{reg}]))/32767.0f)"),
                    7 => format!("uint2(v[{reg}]&65535u,v[{reg}]>>16)"),
                    8 => format!("int2(as_type<short2>(v[{reg}]))"),
                    _ => return Err(unsupported(i)),
                };
                let pair = if k == 0 { "xy" } else { "zw" };
                writeln!(body, "if({ACTIVE}) {name}.{pair}={unpack};").unwrap();
            }
        }
        return Ok(body);
    }
    for name in names {
        for k in 0..4 {
            if i.exp_en() & (1 << k) == 0 {
                continue;
            }
            let ty = if mesh {
                "float"
            } else {
                match spec.color_classes[t as usize] {
                    1 => "uint",
                    2 => "int",
                    _ => "float",
                }
            };
            writeln!(
                body,
                "if({ACTIVE}) {name}[{k}]=as_type<{ty}>(v[{}]);",
                i.exp_src(k)
            )
            .unwrap();
        }
    }
    Ok(body)
}
