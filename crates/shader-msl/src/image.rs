//! Per-instruction Metal resource bindings, derived from scalar provenance.
use super::*;
use rdna::analysis::{self, Prov, ResKind, TableLayout};

#[derive(Clone, Debug)]
pub struct ImageBinding {
    pub pc: u32,
    pub texture: Vec<Prov>,
    /// A statically selected entry in a descriptor V# (if the analysis reports a table).
    pub table: Option<TableLayout>,
    pub sampler: Option<Vec<Prov>>,
    pub written: bool,
    pub unnormalized: bool,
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
    for i in program.iter().filter(|i| i.enc == Enc::Mimg) {
        let (texture, sampler) = *plan.inst_res.get(&i.pc).ok_or_else(|| unsupported(i))?;
        let resource = &plan.resources[texture];
        let table = match resource.kind {
            ResKind::Image => None,
            ResKind::ImageTable
                if resource.layout.count == Some(1) && resource.dwords.len() == 4 =>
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
            texture: resource.dwords.clone(),
            table,
            sampler: sampler.map(|s| plan.resources[s].dwords.clone()),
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
    for (index, binding) in bindings.iter().enumerate() {
        let access = if binding.written {
            "write"
        } else if binding.sampler.is_some() {
            "sample"
        } else {
            "read"
        };
        for (class, ty) in ["float", "uint", "int"].iter().enumerate() {
            // Integer textures cannot be sampled with filtering.
            let a = if class != 0 && access == "sample" {
                "read"
            } else {
                access
            };
            writeln!(
                source,
                "texture2d<{ty}, access::{a}> t{index}_{class} [[id({})]];",
                index * 5 + class
            )
            .unwrap();
        }
        writeln!(
            source,
            "sampler mag{index} [[id({})]]; sampler min{index} [[id({})]];",
            index * 5 + 3,
            index * 5 + 4
        )
        .unwrap();
    }
    source.push_str("};\n");
}

pub(super) fn emit(i: &Inst, index: usize) -> Result<String, Unsupported> {
    emit_stage(i, index, false)
}

pub(super) fn emit_stage(i: &Inst, index: usize, fragment: bool) -> Result<String, Unsupported> {
    let name = i.base_name().ok_or_else(|| unsupported(i))?;
    let sample = matches!(name, "image_sample" | "image_sample_l" | "image_sample_lz");
    let store = matches!(name, "image_store" | "image_store_mip");
    if !(sample || store || matches!(name, "image_load" | "image_load_mip"))
        || i.mimg_dim() != 1
        || i.mimg_a16()
        || i.mimg_tfe_lwe() != 0
        || (sample && i.mimg_d16())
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
    let r = i.mimg_srsrc();
    let d = i.vdst();
    let mut out = format!(
        "if(enabled && ((s[126+lane/32]>>(lane%32))&1u)) {{ uint fmt=(s[{}]>>20)&511u; uint sel=s[{}]; uint cls=0;",
        r + 1,
        r + 3
    );
    out.push_str("switch(fmt){case 20:case 62:case 72:case 75:cls=1;break;case 21:case 63:case 73:case 76:cls=2;break;default:break;} uint4 raw=uint4(0); bool valid=false;");
    let mip = if name.ends_with("_mip") {
        format!("v[{}]", ar(2))
    } else {
        "0u".into()
    };
    if sample {
        let sr = i.mimg_ssamp();
        let lod = if name.ends_with("_l") {
            format!("as_type<float>(v[{}])", ar(2))
        } else if fragment && name == "image_sample" {
            let tex = format!("images.t{index}_0");
            // Derivatives of texel-space coordinates for implicit fragment LOD.
            let uv = format!(
                "float2(as_type<float>(v[{}]),as_type<float>(v[{}]))",
                ar(0),
                ar(1)
            );
            let scale = format!(
                "({}||(s[{sr}]&(1u<<15))?float2(1.0f):float2({tex}.get_width(0),{tex}.get_height(0)))",
                i.mimg_unorm()
            );
            format!("log2(max(length(dfdx({uv})*{scale}),length(dfdy({uv})*{scale})))")
        } else {
            "0.0f".into()
        };
        let tex = format!("images.t{index}_0");
        // Gfx10 picks the minification filter from the clamped LOD even when
        // the mip filter is disabled. Perform mip selection explicitly so
        // unnormalized coordinates also work independently at each level.
        write!(out, "valid=true; uint sampler0=s[{sr}], sampler1=s[{}], sampler2=s[{}]; float lod=clamp(min(max({lod},float(sampler1&4095u)/256.0f),float((sampler1>>12)&4095u)/256.0f),0.0f,float({tex}.get_num_mip_levels()-1)); uint mf=(sampler2>>26)&3u; uint m0=mf==0?0u:mf==2?uint(floor(lod)):uint(floor(lod+0.5f)); uint m1=min(m0+1,{tex}.get_num_mip_levels()-1); float weight=mf==2?fract(lod):0.0f; float2 uv=float2(as_type<float>(v[{}]),as_type<float>(v[{}])); bool unnorm={}||(sampler0&(1u<<15)); float2 uv0=unnorm?uv/float2({tex}.get_width(m0),{tex}.get_height(m0)):uv; float4 val=lod>0.0f?{tex}.sample(images.min{index},uv0,level(float(m0))):{tex}.sample(images.mag{index},uv0,level(float(m0))); if(weight!=0.0f){{float2 uv1=unnorm?uv/float2({tex}.get_width(m1),{tex}.get_height(m1)):uv; float4 second=lod>0.0f?{tex}.sample(images.min{index},uv1,level(float(m1))):{tex}.sample(images.mag{index},uv1,level(float(m1))); val=val*(1.0f-weight)+second*weight;}} raw=as_type<uint4>(val);",sr+1,sr+2,ar(0),ar(1),i.mimg_unorm()).unwrap();
    } else {
        write!(
            out,
            "uint2 xy=uint2(v[{}],v[{}]); uint mip={mip};",
            ar(0),
            ar(1)
        )
        .unwrap();
        if store {
            for (k, c) in (0..4).filter(|c| i.mimg_dmask() >> c & 1 != 0).enumerate() {
                let val = if i.mimg_d16() {
                    let h = format!("ushort(v[{}]>>{})", d + k as u16 / 2, k % 2 * 16);
                    format!("cls==0?as_type<uint>(float(as_type<half>({h}))):uint({h})")
                } else {
                    format!("v[{}]", d + k as u16)
                };
                write!(out, "raw[{c}]={val};").unwrap();
            }
        }
        if store {
            out.push_str("if(fmt==13u||fmt==29u||fmt==71u) for(uint c=0;c<4;c++){float x=as_type<float>(raw[c]); ushort h=as_type<ushort>(half(x)); if(isfinite(x)&&abs(float(as_type<half>(h)))>abs(x)) h--; raw[c]=as_type<uint>(float(as_type<half>(h)));}");
        }
        for (class, ty) in ["float4", "uint4", "int4"].iter().enumerate() {
            let t = format!("images.t{index}_{class}");
            write!(out,"if(cls=={class} && mip<{t}.get_num_mip_levels() && xy.x<{t}.get_width(mip) && xy.y<{t}.get_height(mip)){{").unwrap();
            if store {
                write!(out, "{t}.write(as_type<{ty}>(raw),xy,mip);").unwrap();
            } else {
                write!(out, "valid=true;raw=as_type<uint4>({t}.read(xy,mip));").unwrap();
            }
            out.push_str("}");
        }
    }
    if !store {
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
