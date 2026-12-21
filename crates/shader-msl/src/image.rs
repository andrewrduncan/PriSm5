//! Per-instruction Metal resource bindings, derived from scalar provenance.
use super::*;
use rdna::analysis::{self, Prov, ResKind, TableLayout};

#[derive(Clone, Debug)]
pub struct ImageBinding {
    pub pc: u32,
    pub dim: u32,
    pub texture: Vec<Prov>,
    /// Descriptor V# layout when the instruction selects a table entry.
    pub table: Option<TableLayout>,
    /// Byte extent inferred by analysis for pointer-based descriptor tables.
    pub table_extent: Option<u32>,
    pub sampler: Option<Vec<Prov>>,
    pub written: bool,
    pub point_taps: bool,
    pub depth_compare: bool,
    pub unnormalized: bool,
}

impl ImageBinding {
    pub fn dynamic(&self) -> bool {
        self.table.is_some_and(|t| t.count != Some(1))
    }
    pub fn texture_slots(&self) -> usize {
        if self.dynamic() {
            rdna::translate::IMAGE_TABLE_LEN as usize
        } else {
            1
        }
    }
    pub fn sampled_cube(&self) -> bool {
        self.dim == 3 && self.sampler.is_some()
    }

    pub fn fallback_2d_offset(&self) -> usize {
        3 * self.texture_slots() + 2 + usize::from(self.dynamic())
    }

    pub fn argument_slots(&self) -> usize {
        self.fallback_2d_offset() + if self.sampled_cube() { 3 * self.texture_slots() } else { 0 }
    }
}

pub(super) fn cube_sample(i: &Inst) -> bool {
    i.enc == Enc::Mimg && i.mimg_dim() == 3
        && matches!(i.base_name(), Some("image_sample" | "image_sample_l" | "image_sample_lz"))
}

pub(super) fn bindings(program: &[Inst], user: u16) -> Result<Vec<ImageBinding>, Unsupported> {
    bindings_with_base(program, user, 0)
}

pub(super) fn bindings_with_base(
    program: &[Inst],
    user: u16,
    base: u16,
) -> Result<Vec<ImageBinding>, Unsupported> {
    if !program.iter().any(|i| i.enc == Enc::Mimg) {
        return Ok(Vec::new());
    }
    let plan = analysis::analyze(program, user, base);
    let mut bindings = Vec::new();
    for i in program
        .iter()
        .filter(|i| i.enc == Enc::Mimg && i.base_name() != Some("image_get_resinfo"))
    {
        let (texture, sampler) = *plan.inst_res.get(&i.pc).ok_or_else(|| unsupported(i))?;
        let resource = &plan.resources[texture];
        let table = match resource.kind {
            ResKind::Image => None,
            ResKind::ImageTable if matches!(resource.dwords.len(), 2 | 4) =>
            {
                Some(resource.layout)
            }
            _ => {
                return Err(Unsupported {
                    feature: "dynamic image descriptor table".into(),
                    pc: Some(i.pc),
                });
            }
        };
        if sampler.is_some_and(|s| plan.approximate_samplers.contains(&s)) {
            return Err(Unsupported {
                feature: "dynamic image or sampler descriptor".into(),
                pc: Some(i.pc),
            });
        }
        bindings.push(ImageBinding {
            pc: i.pc,
            dim: i.mimg_dim(),
            texture: resource.dwords.clone(),
            table,
            table_extent: resource.extent,
            sampler: sampler.map(|s| plan.resources[s].dwords.clone()),
            point_taps: matches!(
                i.base_name(),
                Some("image_sample_c_lz" | "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_c_lz_o")
            ),
            depth_compare: matches!(i.base_name(), Some("image_sample_c_lz" | "image_gather4_c_lz_o")),
            written: i.base_name().unwrap_or("").starts_with("image_store"),
            unnormalized: i.mimg_unorm(),
        });
    }
    Ok(bindings)
}

pub(super) fn declare(source: &mut String, bindings: &[ImageBinding]) -> &'static str {
    declare_named(source, bindings, "ImageTable");
    if bindings.is_empty() {
        ""
    } else {
        "constant ImageTable& images [[buffer(5)]], "
    }
}

pub(super) fn declare_named(source: &mut String, bindings: &[ImageBinding], name: &str) {
    if bindings.is_empty() {
        return;
    }
    writeln!(source, "struct {name} {{").unwrap();
    let mut base = 0;
    for (index, binding) in bindings.iter().enumerate() {
        let slots = binding.texture_slots();
        let access = if binding.written {
            "write"
        } else if binding.sampler.is_some() {
            "sample"
        } else {
            "read"
        };
        let shape = match binding.dim {
            2 => "texture3d",
            3 if binding.sampler.is_some() => "texturecube_array",
            3 | 4 | 5 => "texture2d_array",
            _ => "texture2d",
        };
        for (class, ty) in ["float", "uint", "int"].iter().enumerate() {
            let a = if class != 0 && access == "sample" && binding.depth_compare {
                "read"
            } else {
                access
            };
            if binding.dynamic() {
                writeln!(
                    source,
                    "array<{shape}<{ty},access::{a}>,{slots}> t{index}_{class} [[id({})]];",
                    base + class * slots
                )
                .unwrap();
            } else {
                writeln!(
                    source,
                    "{shape}<{ty},access::{a}> t{index}_{class} [[id({})]];",
                    base + class
                )
                .unwrap();
            }
        }
        writeln!(
            source,
            "sampler mag{index} [[id({})]]; sampler min{index} [[id({})]];",
            base + 3 * slots,
            base + 3 * slots + 1
        )
        .unwrap();
        if binding.dynamic() {
            writeln!(
                source,
                "constant uint* desc{index} [[id({})]];",
                base + 3 * slots + 2
            )
            .unwrap();
        }
        if binding.sampled_cube() {
            let tex_base = base + binding.fallback_2d_offset();
            for (class, ty) in ["float", "uint", "int"].iter().enumerate() {
                let id = tex_base + class * slots;
                if binding.dynamic() {
                    writeln!(source, "array<texture2d<{ty},access::sample>,{slots}> d{index}_{class} [[id({id})]];").unwrap();
                } else {
                    writeln!(source, "texture2d<{ty},access::sample> d{index}_{class} [[id({id})]];").unwrap();
                }
            }
        }
        base += binding.argument_slots();
    }
    source.push_str("};\n");
}

pub(super) fn emit(i: &Inst, index: usize, dynamic: bool) -> Result<String, Unsupported> {
    emit_stage(i, index, false, dynamic)
}

pub(super) fn emit_stage(
    i: &Inst,
    index: usize,
    fragment: bool,
    dynamic: bool,
) -> Result<String, Unsupported> {
    let native = emit_shape(i, index, fragment, dynamic, false)?;
    if cube_sample(i) {
        let t = i.mimg_srsrc() + 3;
        let flat = emit_shape(i, index, fragment, dynamic, true)?;
        Ok(format!("if(s[{t}]>>28==9u) {{ {flat} }} else {{ {native} }}"))
    } else {
        Ok(native)
    }
}

fn emit_shape(i: &Inst, index: usize, fragment: bool, dynamic: bool, flat_cube: bool) -> Result<String, Unsupported> {
    let name = i.base_name().ok_or_else(|| unsupported(i))?;
    if name == "image_get_resinfo" && !i.mimg_a16() && !i.mimg_d16() && i.mimg_tfe_lwe() == 0 {
        let r = i.mimg_srsrc();
        let d = i.vdst();
        let a = i.w1 & 255;
        let mut out = format!(
            "if(enabled && ((s[126+lane/32]>>(lane%32))&1u)) {{ uint mip=v[{a}]; uint4 info=uint4(max(1u,(((s[{}]>>30)|((s[{}]&4095u)<<2))+1u)>>min(mip,31u)),max(1u,(((s[{}]>>14)&16383u)+1u)>>min(mip,31u)),(s[{}]&8191u)+1u,((s[{}]>>16)&15u)-((s[{}]>>12)&15u)+1u);",
            r + 1,
            r + 2,
            r + 2,
            r + 4,
            r + 3,
            r + 3
        );
        for (k, c) in (0..4).filter(|c| i.mimg_dmask() >> c & 1 != 0).enumerate() {
            write!(out, "v[{}]=info[{c}];", d + k as u16).unwrap();
        }
        out.push('}');
        return Ok(out);
    }
    let sample = matches!(
        name,
        "image_sample"
            | "image_sample_l"
            | "image_sample_lz"
            | "image_sample_d"
            | "image_sample_c_lz"
            | "image_gather4_lz"
            | "image_gather4_lz_o"
            | "image_gather4_c_lz_o"
            | "image_sample_lz_o"
    );
    let compare = matches!(name, "image_sample_c_lz" | "image_gather4_c_lz_o");
    let gather = matches!(name, "image_gather4_lz" | "image_gather4_lz_o" | "image_gather4_c_lz_o");
    let offset = name.ends_with("_o");
    let store = matches!(name, "image_store" | "image_store_mip");
    if !(sample || store || matches!(name, "image_load" | "image_load_mip"))
        || i.mimg_dim() > 5
        || i.mimg_a16()
        || i.mimg_tfe_lwe() != 0
        || ((compare || offset) && !matches!(i.mimg_dim(), 0 | 1 | 4 | 5))
        || (gather && (!matches!(i.mimg_dim(), 1 | 5) || i.mimg_dmask().count_ones() != 1))
        || (gather && compare && i.mimg_dmask() != 1)
        || (sample && i.mimg_d16())
        || (name == "image_sample_d" && i.mimg_dim() == 3)
    {
        return Err(unsupported(i));
    }
    let ar = |k: usize| {
        let base = (i.w1 & 255) as usize;
        if k != 0 && i.nsa.iter().any(|&x| x != 0) {
            i.nsa[k - 1] as usize
        } else {
            base + k
        }
    };
    let dim = if flat_cube { 1 } else { i.mimg_dim() };
    let coords = match i.mimg_dim() {
        0 => 1,
        1 | 4 => 2,
        _ => 3,
    };
    let array = matches!(dim, 4 | 5) || dim == 3 && !sample;
    let r = i.mimg_srsrc();
    let d = i.vdst();
    let mut out = format!(
        "if(enabled && ((s[126+lane/32]>>(lane%32))&1u)) {{ uint fmt=(s[{}]>>20)&511u; uint sel=s[{}]; uint cls=0;",
        r + 1,
        r + 3
    );
    out.push_str("switch(fmt){case 5:case 18:case 20:case 62:case 72:case 75:cls=1;break;case 6:case 19:case 21:case 63:case 73:case 76:cls=2;break;default:break;} uint4 raw=uint4(0); bool valid=false;");
    let subscript = if dynamic { "[slot]" } else { "" };
    if dynamic {
        write!(
            out,
            "constant uint* desc=images.desc{index}; uint slot=0; for(;slot<desc[0];slot++) {{ if("
        )
        .unwrap();
        for k in 0..8 {
            if k != 0 {
                out.push_str("&&");
            }
            write!(out, "desc[1+slot*8+{k}]==s[{}]", r + k).unwrap();
        }
        out.push_str(") break; } if(slot<desc[0]) {");
    }
    let mip = if name.ends_with("_mip") {
        format!("v[{}]", ar(coords))
    } else {
        "0u".into()
    };
    if sample {
        let sr = i.mimg_ssamp();
        let gdims = match dim {
            0 | 4 => 1,
            2 => 3,
            _ => 2,
        };
        let gradient = name == "image_sample_d";
        let coord_base = if gradient {
            2 * gdims
        } else {
            usize::from(compare) + usize::from(offset)
        };
        let raw_f = |k| format!("as_type<float>(v[{}])", ar(k));
        let f = |k| raw_f(coord_base + k);
        let classes = if compare { &["float4"][..] } else { &["float4", "uint4", "int4"][..] };
        for (class, value_type) in classes.iter().enumerate() {
            write!(out, "if(cls=={class}){{").unwrap();
            let field = if flat_cube { 'd' } else { 't' };
            let tex = format!("images.{field}{index}_{class}{subscript}");
            let (coord_type, uv, size_expr) = match dim {
                2 => (
                    "float3",
                    format!("float3({},{},{})", f(0), f(1), f(2)),
                    format!("float3({tex}.get_width(MIP),{tex}.get_height(MIP),{tex}.get_depth(MIP))"),
                ),
                3 => (
                    "float3",
                    format!(
                        "cube_direction({},{},fmod(round({}),8.0f))",
                        f(0),
                        f(1),
                        f(2)
                    ),
                    "float3(1.0f)".into(),
                ),
                0 | 4 => (
                    "float2",
                    format!("float2({},0.5f)", f(0)),
                    format!("float2({tex}.get_width(MIP),1.0f)"),
                ),
                _ => (
                    "float2",
                    format!("float2({},{})", f(0), f(1)),
                    format!("float2({tex}.get_width(MIP),{tex}.get_height(MIP))"),
                ),
            };
            let layer = if dim == 3 {
                format!(",uint(max(0.0f,floor(round({})/8.0f)))", f(2))
            } else if array {
                format!(",uint(max(0.0f,round({})))", f(coords - 1))
            } else {
                String::new()
            };
            let layer = if layer.is_empty() {
                layer
            } else {
                write!(
                    out,
                    "uint layer_index={}; if(layer_index<{tex}.get_array_size()){{",
                    &layer[1..]
                )
                .unwrap();
                ",layer_index".into()
            };
            let size = |m: &str| size_expr.replace("MIP", m);
            let lod = if gradient {
                let direction = |start| {
                    let mut args = (start..start + gdims).map(raw_f).collect::<Vec<_>>();
                    if gdims == 1 {
                        args.push("0.0f".into());
                    }
                    format!("{coord_type}({})", args.join(","))
                };
                let scale = format!(
                    "({}||(s[{sr}]&(1u<<15))?{coord_type}(1.0f):{})",
                    i.mimg_unorm(),
                    size("0")
                );
                format!(
                    "log2(max(length({}*{scale}),length({}*{scale})))",
                    direction(0),
                    direction(gdims)
                )
            } else if name.ends_with("_l") {
                f(coords)
            } else if fragment && name == "image_sample" {
                let scale = format!(
                    "({}||(s[{sr}]&(1u<<15))?{coord_type}(1.0f):{})",
                    i.mimg_unorm(),
                    size("0")
                );
                format!("log2(max(length(dfdx({uv})*{scale}),length(dfdy({uv})*{scale})))")
            } else {
                "0.0f".into()
            };
            if gather {
                let channel = i.mimg_dmask().trailing_zeros();
                write!(out, "valid=true; float2 uv={uv}; float2 extent={}; bool unnorm={}||(s[{sr}]&(1u<<15)); float2 origin=floor((unnorm?uv:uv*extent)-0.5f+1.0f/512.0f)+0.5f; uint component=(sel>>{}u)&7u;",size("0"),i.mimg_unorm(),channel*3).unwrap();
                if offset {
                    let reg = ar(0);
                    write!(out, "origin+=float2(int(v[{reg}]<<26)>>26,int(v[{reg}]<<18)>>26);").unwrap();
                }
                if compare {
                    write!(out, "float reference={}; uint func=(s[{sr}]>>12)&7u;", raw_f(usize::from(offset))).unwrap();
                }
                for (k, (x, y)) in [(0, 1), (1, 1), (1, 0), (0, 0)].into_iter().enumerate() {
                    write!(out, "{value_type} val{k}={tex}.sample(images.mag{index},(origin+float2({x},{y}))/extent{layer},level(0.0f));").unwrap();
                    if compare {
                        write!(out, "raw[{k}]=as_type<uint>(rdna_depth_compare(reference,val{k}.x,func));").unwrap();
                    } else {
                        let one = if class == 0 { "0x3f800000u" } else { "1u" };
                        write!(out, "raw[{k}]=component>=4?as_type<uint>(val{k}[component-4]):component==1?{one}:0u;").unwrap();
                    }
                }
            } else if compare {
                let reference = raw_f(0);
                write!(out, "valid=true; uint sampler0=s[{sr}], sampler1=s[{}], sampler2=s[{}]; float lod=clamp(float(sampler1&4095u)/256.0f,0.0f,float({tex}.get_num_mip_levels()-1)); uint mf=(sampler2>>26)&3u; uint m0=mf==0?0u:mf==2?uint(floor(lod)):uint(floor(lod+0.5f)); uint m1=min(m0+1,{tex}.get_num_mip_levels()-1); float weight=mf==2?fract(lod):0.0f; float2 uv={uv}; bool unnorm={}||(sampler0&(1u<<15)); float reference={reference}; uint func=(sampler0>>12)&7u; bool linear=((sampler2>>(lod>0.0f?22u:20u))&1u)!=0u; float result=0.0f; for(uint mi=0;mi<(weight!=0.0f?2u:1u);mi++){{ uint mip=mi==0?m0:m1; float2 extent={}; float2 coord=unnorm?uv:uv*extent; float2 footprint=coord-0.5f; float2 fraction=fract(footprint); float2 origin=linear?floor(footprint)+0.5f:floor(coord)+0.5f; float value=0.0f; for(uint tap=0;tap<(linear?4u:1u);tap++){{ float2 offset=float2(tap&1u,tap>>1u); float texel={tex}.sample(images.mag{index},(origin+offset)/extent{layer},level(float(mip))).x; float passed=rdna_depth_compare(reference,texel,func); float2 weights=mix(1.0f-fraction,fraction,offset); value+=passed*(linear?weights.x*weights.y:1.0f); }} result+=value*(mi==0?1.0f-weight:weight); }} raw=as_type<uint4>(float4(result,0.0f,0.0f,1.0f));",sr+1,sr+2,i.mimg_unorm(),size("mip")).unwrap();
            } else {
                let offset = if offset {
                    let reg = ar(0);
                    format!("float2(int(v[{reg}]<<26)>>26,int(v[{reg}]<<18)>>26)")
                } else {
                    "float2(0.0f)".into()
                };
                let offset0 = if name == "image_sample_lz_o" {
                    format!("+{offset}/{}", size("m0"))
                } else {
                    String::new()
                };
                let offset1 = if name == "image_sample_lz_o" {
                    format!("+{offset}/{}", size("m1"))
                } else {
                    String::new()
                };
                write!(out,"valid=true; uint sampler0=s[{sr}], sampler1=s[{}], sampler2=s[{}]; float lod=clamp(min(max({lod},float(sampler1&4095u)/256.0f),float((sampler1>>12)&4095u)/256.0f),0.0f,float({tex}.get_num_mip_levels()-1)); uint mf=(sampler2>>26)&3u; uint m0=mf==0?0u:mf==2?uint(floor(lod)):uint(floor(lod+0.5f)); {coord_type} uv={uv}; bool unnorm={}||(sampler0&(1u<<15)); {coord_type} uv0=(unnorm?uv/{}:uv){offset0}; {value_type} val=lod>0.0f?{tex}.sample(images.min{index},uv0{layer},level(float(m0))):{tex}.sample(images.mag{index},uv0{layer},level(float(m0)));",sr+1,sr+2,i.mimg_unorm(),size("m0")).unwrap();
                if class == 0 {
                    write!(out,"uint m1=min(m0+1,{tex}.get_num_mip_levels()-1); float weight=mf==2?fract(lod):0.0f; if(weight!=0.0f){{{coord_type} uv1=(unnorm?uv/{}:uv){offset1}; float4 second=lod>0.0f?{tex}.sample(images.min{index},uv1{layer},level(float(m1))):{tex}.sample(images.mag{index},uv1{layer},level(float(m1))); val=val*(1.0f-weight)+second*weight;}}",size("m1")).unwrap();
                }
                out.push_str("raw=as_type<uint4>(val);");
            }
            if !layer.is_empty() {
                out.push('}');
            }
            out.push('}');
        }
    } else {
        let y = if matches!(dim, 0 | 4) {
            "0u".into()
        } else {
            format!("v[{}]", ar(1))
        };
        let z = if coords == 3 {
            format!("v[{}]", ar(2))
        } else if dim == 4 {
            format!("v[{}]", ar(1))
        } else {
            "0u".into()
        };
        if dim == 2 {
            write!(out, "uint3 xy=uint3(v[{}],{y},{z}); uint mip={mip};", ar(0)).unwrap();
        } else {
            write!(
                out,
                "uint2 xy=uint2(v[{}],{y}); uint slice={z}; uint mip={mip};",
                ar(0)
            )
            .unwrap();
        }
        let layer = if array { ",slice" } else { "" };
        if store {
            for (k, c) in (0..4).filter(|c| i.mimg_dmask() >> c & 1 != 0).enumerate() {
                let val = if i.mimg_d16() {
                    let h = format!("ushort(v[{}]>>{})", d + k as u16 / 2, k % 2 * 16);
                    format!("cls==0?as_type<uint>(float(as_type<half>({h}))):cls==2?as_type<uint>(int(as_type<short>({h}))):uint({h})")
                } else {
                    format!("v[{}]", d + k as u16)
                };
                write!(out, "raw[{c}]={val};").unwrap();
            }
        }
        if store {
            out.push_str("if(fmt==5u||fmt==18u) raw=min(raw,uint4(255u)); if(fmt==6u||fmt==19u) raw=as_type<uint4>(clamp(as_type<int4>(raw),int4(-128),int4(127)));");
            out.push_str("if(fmt==13u||fmt==29u||fmt==71u) for(uint c=0;c<4;c++){float x=as_type<float>(raw[c]); ushort h=as_type<ushort>(half(x)); if(isfinite(x)&&abs(float(as_type<half>(h)))>abs(x)) h--; raw[c]=as_type<uint>(float(as_type<half>(h)));}");
        }
        for (class, ty) in ["float4", "uint4", "int4"].iter().enumerate() {
            let t = format!("images.t{index}_{class}{subscript}");
            let bound = if dim == 2 {
                format!("&& xy.z<{t}.get_depth(mip)")
            } else if array {
                format!("&& slice<{t}.get_array_size()")
            } else {
                String::new()
            };
            write!(out,"if(cls=={class} && mip<{t}.get_num_mip_levels() && xy.x<{t}.get_width(mip) && xy.y<{t}.get_height(mip){bound}){{").unwrap();
            if store {
                write!(out, "{t}.write(as_type<{ty}>(raw),xy{layer},mip);").unwrap();
            } else {
                write!(
                    out,
                    "valid=true;raw=as_type<uint4>({t}.read(xy{layer},mip));"
                )
                .unwrap();
            }
            out.push_str("}");
        }
    }
    if dynamic {
        out.push('}');
    }
    if gather {
        for k in 0..4 {
            write!(out, "v[{}]=valid?raw[{k}]:0u;", d + k).unwrap();
        }
    } else if !store {
        for (k, c) in (0..4).filter(|c| i.mimg_dmask() >> c & 1 != 0).enumerate() {
            write!(out,"uint sw{k}=(sel>>{})&7u; uint x{k}=!valid?0u:sw{k}>=4?raw[sw{k}-4]:sw{k}==1?(cls==0?0x3f800000u:1u):0u;",c*3).unwrap();
            if i.mimg_d16() {
                let reg = d + k as u16 / 2;
                write!(out,"uint h{k}=cls==0?uint(as_type<ushort>(half(as_type<float>(x{k})))):x{k}&65535u;").unwrap();
                if k % 2 == 0 {
                    write!(out, "v[{reg}]=h{k};").unwrap();
                } else {
                    write!(out, "v[{reg}]|=h{k}<<16;").unwrap();
                }
            } else {
                write!(out, "v[{}]=x{k};", d + k as u16).unwrap();
            }
        }
    }
    out.push('}');
    Ok(out)
}
