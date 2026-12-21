//! Compute shader translation for wave32 and wave64 Metal SIMD groups.
use rdna::{Enc, Ext, Inst};
mod buffer_format;
mod flow;
mod graphics;
mod image;
mod registers;
mod wave;
pub use graphics::{Graphics, GraphicsMsl, graphics_metadata, translate_graphics, translate_rectangles, translate_vertices, vertex_route};
pub use image::ImageBinding;
use std::fmt::{self, Write};

#[derive(Debug)]
pub struct Msl {
    pub source: String,
    pub images: Vec<ImageBinding>,
    pub entry: &'static str,
    /// Required Metal SIMD width.
    pub simd_width: u32,
    pub lds_bytes: u32,
    /// Zero-initialized scratch storage required per dispatched thread, at buffer(4).
    pub scratch_bytes_per_lane: u32,
    /// Guest wave width. Dispatch whole waves in a one-dimensional threadgroup.
    pub wave_width: u32,
}

#[derive(Debug)]
pub struct Unsupported {
    pub feature: String,
    pub pc: Option<u32>,
}
impl fmt::Display for Unsupported {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.feature)?;
        if let Some(pc) = self.pc {
            write!(f, " at {pc:#x}")?;
        }
        Ok(())
    }
}
impl std::error::Error for Unsupported {}

fn unsupported(i: &Inst) -> Unsupported {
    Unsupported {
        feature: i.base_name().unwrap_or("unknown opcode").into(),
        pc: Some(i.pc),
    }
}

fn operand(i: &Inst, op: u16) -> String {
    match op {
        0..=124 | 126..=127 => format!("s[{op}]"),
        125 | 235 | 237 => "0u".into(),
        128..=192 => format!("{}u", op - 128),
        193..=208 => format!("{}u", (192i32 - op as i32) as u32),
        240..=247 => format!(
            "{}u",
            [0.5f32, -0.5, 1., -1., 2., -2., 4., -4.][(op - 240) as usize].to_bits()
        ),
        248 => "0x3e22f983u".into(),
        251 => "uint((s[106]|s[107])==0)".into(),
        252 => "uint((s[126]|s[127])==0)".into(),
        253 => "uint(scc)".into(),
        255 => format!("{}u", i.lit.unwrap_or(0)),
        256..=511 => format!("v[{}]", op - 256),
        _ => format!("invalid_operand_{op}"),
    }
}

const PRELUDE: &str = r#"
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
struct Region { ulong base; ulong size; device uchar* address; };
struct RegionTable { ulong count; };
__attribute__((noinline)) device uchar* resolve(constant RegionTable* r, ulong addr, uint width) {
    constant Region* entries=(constant Region*)(r+1);
    ulong lo=0, hi=uint(r->count);
    while(lo<hi) {
        ulong mid=lo+(hi-lo)/2;
        if(entries[mid].base<=addr) lo=mid+1; else hi=mid;
    }
    if(!lo) return nullptr;
    constant Region& e=entries[lo-1];
    ulong off=addr-e.base;
    return off<=e.size && width<=e.size-off ? e.address+off : nullptr;
}
device uchar* resolve_read(constant RegionTable* r, ulong addr, uint width) {
    constant Region* snapshots=(constant Region*)(r+1)+uint(r->count);
    for(uint i=0;i<uint(r->count>>32);i++) {
        constant Region& e=snapshots[i];
        if(addr>=e.base && addr-e.base<=e.size && width<=e.size-(addr-e.base))
            return e.address+(addr-e.base);
    }
    return resolve(r,addr,width);
}
uint load_word(constant RegionTable* r, ulong addr) {
    device uchar* p=resolve_read(r,addr,4);
    if (!p) return 0;
    return uint(p[0]) | uint(p[1])<<8 | uint(p[2])<<16 | uint(p[3])<<24;
}
uint load_ushort(constant RegionTable* r, ulong addr) {
    device uchar* p=resolve_read(r,addr,2);
    return p?uint(p[0])|(uint(p[1])<<8):0u;
}
void store_word(constant RegionTable* r, ulong addr, uint x, uint width) {
    device uchar* p=resolve(r,addr,width);
    if (p) for (uint k=0;k<width;k++) p[k]=uchar(x>>(8*k));
}
uint atomic_add_word(constant RegionTable* r,ulong addr,uint x) {
    if ((addr&3ul)!=0) return 0;
    device uchar* p=resolve(r,addr,4);
    return p ? atomic_fetch_add_explicit((device atomic_uint*)p,x,memory_order_relaxed) : 0u;
}
uint atomic_or_word(constant RegionTable* r,ulong addr,uint x) {
    if ((addr&3ul)!=0) return 0;
    device uchar* p=resolve(r,addr,4);
    return p ? atomic_fetch_or_explicit((device atomic_uint*)p,x,memory_order_relaxed) : 0u;
}
uint atomic_umax_word(constant RegionTable* r,ulong addr,uint x) {
    if ((addr&3ul)!=0) return 0;
    device uchar* p=resolve(r,addr,4);
    return p ? atomic_fetch_max_explicit((device atomic_uint*)p,x,memory_order_relaxed) : 0u;
}
bool within(uint desc, uint stride, uint records, uint idx, ulong off, uint soff, uint width) {
    if (((desc>>12)&127)==0) return false;
    switch ((desc>>28)&3) {
        case 0: return idx<records && off+width<=stride;
        case 1: return idx<records;
        case 2: return records!=0;
        default: return off+soff+width<=records;
    }
}
uint lds_read(threadgroup uchar* p,uint addr,uint size) {
    uint x=0; for(uint k=0;k<4;k++) if(ulong(addr)+k<size) x|=uint(p[addr+k])<<(8*k); return x;
}
void lds_write(threadgroup uchar* p,uint addr,uint size,uint x) {
    for(uint k=0;k<4;k++) if(ulong(addr)+k<size) p[addr+k]=uchar(x>>(8*k));
}
float ftz(float x) { uint b=as_type<uint>(x); return (b&0x7f800000u)==0 ? as_type<float>(b&0x80000000u) : x; }
float rdna_depth_compare(float ref,float texel,uint func) { switch(func) {case 1:return ref<texel;case 2:return ref==texel;case 3:return ref<=texel;case 4:return ref>texel;case 5:return ref!=texel;case 6:return ref>=texel;case 7:return 1.0f;default:return 0.0f;} }
float4 rdna_cube(float x,float y,float z) {
    float ax=fabs(x), ay=fabs(y), az=fabs(z);
    if(az>=ax && az>=ay) return float4(z<0.0f?5.0f:4.0f,z<0.0f?-x:x,-y,2.0f*z);
    if(ay>=ax) return float4(y<0.0f?3.0f:2.0f,x,y<0.0f?-z:z,2.0f*y);
    return float4(x<0.0f?1.0f:0.0f,x<0.0f?z:-z,-y,2.0f*x);
}
float rdna_min(float a,float b) {if(isnan(a))return b;if(isnan(b))return a;if(a==b)return signbit(a)?a:b;return min(a,b);}
float rdna_max(float a,float b) {if(isnan(a))return b;if(isnan(b))return a;if(a==b)return signbit(a)?b:a;return max(a,b);}
ulong wave_ballot(bool p, threadgroup uint* exchange, uint tid) {
    uint bits=uint((ulong)(simd_vote::vote_t)simd_ballot(p));
    if ((tid&31u)==0) exchange[tid/32]=bits;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ulong mask=ulong(exchange[(tid/64)*2])|(ulong(exchange[(tid/64)*2+1])<<32);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return mask;
}
uint wave_or(uint value, threadgroup uint* exchange, uint tid) {
    uint half_mask=simd_or(value);
    if((tid&31u)==0u) exchange[tid/32]=half_mask;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint result=exchange[(tid/64)*2]|exchange[(tid/64)*2+1];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
uint wave_read(uint value, uint from, threadgroup uint* exchange, uint tid) {
    exchange[tid]=value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint result=exchange[(tid&~63u)+from];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return result;
}
uint bfe(uint a,uint b,uint c,bool sign) {
    uint off=b&31u, width=c&31u;
    if(!width)return 0;
    uint r=a>>off;
    if(sign) { r=uint(int(a)>>off); return uint(int(r<<(32-width))>>(32-width)); }
    return r&((1u<<width)-1u);
}
bool class_f32(float x, uint mask) {
    uint b=as_type<uint>(x), magnitude=b&0x7fffffffu;
    bool neg=(b>>31)!=0;
    uint cls=magnitude>0x7f800000u?((b&0x400000u)?1u:0u):
        magnitude==0x7f800000u?(neg?2u:9u):
        magnitude==0?(neg?5u:6u):
        magnitude<0x800000u?(neg?4u:7u):(neg?3u:8u);
    return ((mask>>cls)&1u)!=0;
}
uint half_rtz(float x) {
    uint b=as_type<uint>(x), sign=(b>>16)&0x8000u, m=b&0x7fffffu;
    int e=int((b>>23)&255u)-112;
    if(e==143) return sign|0x7c00u|(m?0x200u:0u);
    if(e>=31) return sign|0x7bffu;
    if(e<-10) return sign;
    if(e<=0) return sign|((m|0x800000u)>>(14-e));
    return sign|(uint(e)<<10)|(m>>13);
}
uint sdwa_select(uint x, uint sel, bool sign) {
    if(sel==6) return x;
    uint width=sel<4?8:16;
    uint offset=sel<4?8*sel:16*(sel-4);
    return bfe(x,offset,width,sign);
}
uint sdwa_write(uint old, uint x, uint sel, uint unused) {
    if(sel==6) return x;
    uint width=sel<4?8:16;
    uint offset=sel<4?8*sel:16*(sel-4);
    uint mask=(1u<<width)-1u;
    uint field=(x&mask)<<offset;
    if(unused==2) return (old&~(mask<<offset))|field;
    if(unused==1) return bfe(x,0,width,true)<<offset;
    return field;
}
uint perm(uint a,uint b,uint c) {
    ulong bits=(ulong(a)<<32)|b; uint r=0;
    for(uint i=0;i<4;i++){uint k=(c>>(8*i))&255; uint x=k<8?uint(bits>>(8*k))&255:k<12?((bits>>(8*(2*(k-8)+1)))&128?255:0):k==12?0:255; r|=x<<(8*i);}
    return r;
}
uint byte_math(uint a,uint b,uint c,uint mode) {
    uint r=0; for(uint i=0;i<4;i++){uint x=(a>>(8*i))&255,y=(b>>(8*i))&255;
    if(mode==0)r|=((x+y+((c>>(8*i))&1))>>1)<<(8*i);
    else if(mode!=3||y)r+=max(x,y)-min(x,y);}
    return mode==0?r:c+(mode==2?r<<16:r);
}
uint read_component(constant RegionTable* r,ulong addr,uint bit,uint width) {
    ulong result=0;
    uint shift=bit%8, bytes=(shift+width+7)/8;
    for(uint k=0;k<bytes;k++) {
        device uchar* p=resolve_read(r,addr+bit/8+k,1);
        if(p) result|=ulong(*p)<<(8*k);
    }
    return uint(result>>shift)&(width==32?~0u:(1u<<width)-1u);
}
float3 cube_direction(float s,float t,float face) {
    float a=(s-1.5f)*2.0f,b=(t-1.5f)*2.0f;
    switch(int(rint(face))) { case 0:return float3(1,-b,-a); case 1:return float3(-1,-b,a); case 2:return float3(a,1,b); case 3:return float3(a,-1,-b); case 4:return float3(a,-b,1); default:return float3(-a,-b,-1); }
}
ulong whole_quad_mask(ulong x) { x=(x|(x>>1)|(x>>2)|(x>>3))&0x1111111111111111ul; return x*15ul; }
uint lane_mask(uint lane, bool p) { return p ? (1u<<lane) : 0u; }
uint ballot(bool p) { return uint((ulong)(simd_vote::vote_t)simd_ballot(p)); }
"#;

/// Version of the dispatch ABI and generated shader code.
pub const VERSION: u32 = 15;

/// Whether the compute program uses the title's verified per-lane lowering.
pub fn per_lane_dispatch(code: &[u32]) -> bool {
    wave::per_lane_mode(code).is_some()
}

/// Whether a sampled instruction can bind a 2D view for its cube address.
pub fn has_cube_sample(code: &[Inst]) -> bool {
    code.iter().any(image::cube_sample)
}
pub const CODE_BASE_BUFFER: usize = 7;
pub const IMAGE_BUFFER: usize = 5;
pub const USER_BUFFER: usize = 2;
pub const REGION_BUFFER: usize = 3;
pub const SCRATCH_BUFFER: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Launch {
    pub user_sgprs: u16,
    pub rsrc1: u32,
    pub rsrc2: u32,
    pub threads: [u32; 3],
    pub wave64: bool,
}

impl Launch {
    pub fn metal_threads(&self) -> Option<u32> {
        let n = self
            .threads
            .iter()
            .try_fold(1u32, |n, &x| n.checked_mul(x.max(1)))?;
        let wave = if self.wave64 { 64 } else { 32 };
        (n <= 1024).then(|| n.div_ceil(wave) * wave)
    }
}

pub fn translate_dispatch(code: &[u32], launch: &Launch) -> Result<Msl, Unsupported> {
    translate(code, launch, false)
}

/// Indirect dispatch dimensions are only known on the GPU. Use lane-private
/// scratch so allocating it does not require reading the indirect arguments.
pub fn translate_indirect_dispatch(code: &[u32], launch: &Launch) -> Result<Msl, Unsupported> {
    translate(code, launch, true)
}

/// Resource bindings and scratch requirements for a previously translated dispatch.
pub fn dispatch_metadata(
    code: &[u32],
    launch: &Launch,
    indirect: bool,
) -> Result<(u32, Vec<ImageBinding>), Unsupported> {
    let program = rdna::decode_program(code).map_err(|e| Unsupported {
        feature: e.0,
        pc: None,
    })?;
    Ok((
        scratch_requirement(&program, indirect),
        image::bindings(&program, launch.user_sgprs)?,
    ))
}

fn scratch_requirement(program: &[Inst], indirect: bool) -> u32 {
    if !indirect && program.iter().any(|i| i.enc == Enc::Scratch) {
        rdna::translate::SCRATCH_DWORDS * 4
    } else {
        0
    }
}

fn translate(code: &[u32], launch: &Launch, indirect: bool) -> Result<Msl, Unsupported> {
    let Launch {
        user_sgprs,
        rsrc2,
        threads,
        wave64,
        ..
    } = *launch;
    let [sx, sy, sz] = threads.map(|x| x.max(1));
    let total = launch.metal_threads().ok_or_else(|| Unsupported {
        feature: "workgroup size".into(),
        pc: None,
    })?;
    let lds_bytes = ((rsrc2 >> 15) & 0x1ff) * 512;
    if user_sgprs > 16 {
        return Err(Unsupported {
            feature: "user SGPR count".into(),
            pc: None,
        });
    }
    let program = rdna::decode_program(code).map_err(|e| Unsupported {
        feature: e.0,
        pc: None,
    })?;
    let plan = wave::Plan::new(code, &program, wave64);
    let uses_scratch = program.iter().any(|i| i.enc == Enc::Scratch);
    let mut source = String::from(PRELUDE);
    if plan.per_lane {
        source.push_str(r#"uint lane_fetch(uint value, uint from) {
    uint present=ballot(true);
    uint result=simd_shuffle(value,ushort(from));
    return (present>>from)&1u ? result : 0u;
}
"#);
    }
    if buffer_format::needed(&program) {
        buffer_format::declare(&mut source);
    }
    let images = image::bindings(&program, user_sgprs)?;
    let image_arg = image::declare(&mut source, &images);
    writeln!(source, "kernel void rdna_main(constant uint* user [[buffer(2)]], constant RegionTable* regions [[buffer(3)]], device uint* scratch [[buffer(4)]], constant ulong& code_base [[buffer(7)]], {image_arg}uint tid [[thread_index_in_threadgroup]], uint3 group [[threadgroup_position_in_grid]], uint3 grid_groups [[threadgroups_per_grid]], uint3 group_size [[threads_per_threadgroup]]) {{").unwrap();
    if indirect && uses_scratch {
        writeln!(
            source,
            "thread uint lane_scratch[{}]={{0}};",
            rdna::translate::SCRATCH_DWORDS
        )
        .unwrap();
    }
    let register_start = source.len();
    let wave = if wave64 { 64 } else { 32 };
    writeln!(source, "uint lane=tid%{wave}u; uint s[128]={{0}}, v[256]={{0}}; bool scc=false; bool live=tid<{}u; ulong grid_index=(ulong(group.z)*grid_groups.y*grid_groups.x+ulong(group.y)*grid_groups.x+group.x)*{total}u+tid; v[0]=tid%{sx}u;", sx*sy*sz).unwrap();
    for j in 0..user_sgprs {
        writeln!(source, "s[{j}]=user[{j}];").unwrap();
    }
    if (rsrc2 >> 11) & 3 >= 1 {
        writeln!(source, "v[1]=(tid/{sx}u)%{sy}u;").unwrap();
    }
    if (rsrc2 >> 11) & 3 >= 2 {
        writeln!(source, "v[2]=tid/{}u;", sx * sy).unwrap();
    }
    let mut sp = user_sgprs;
    for (k, dim) in ["x", "y", "z"].iter().enumerate() {
        if rsrc2 & (1 << (7 + k)) != 0 {
            writeln!(source, "s[{sp}]=group.{dim};").unwrap();
            sp += 1;
        }
    }
    if rsrc2 & (1 << 10) != 0 {
        writeln!(
            source,
            "s[{sp}]={}u | ((tid/{wave}u)<<6) | (uint(tid<{wave}u)<<31);",
            total / wave
        )
        .unwrap();
    }
    if wave64 && !plan.per_lane {
        source.push_str("threadgroup uint exchange[1024]; threadgroup uint wave_pcs[16];\n");
    }
    // Launch dimensions already give the exact EXEC mask of each initial wave.
    if plan.per_lane {
        source.push_str("s[126]=uint(live);\n");
    } else {
        writeln!(source, "uint wave_start=(tid/{wave}u)*{wave}u; uint lanes=clamp(int({}u)-int(wave_start),0,{wave}); s[126]=lanes>=32u?~0u:(1u<<(lanes&31u))-1u;", sx*sy*sz).unwrap();
        if wave64 {
            source.push_str("s[127]=lanes>=64u?~0u:lanes<=32u?0u:(1u<<(lanes&31u))-1u;\n");
        }
    }
    if program.iter().any(|i| i.enc == Enc::Ds) {
        writeln!(source, "threadgroup uchar lds[{}]; for(uint j=tid;j<{};j+=group_size.x) lds[j]=0; threadgroup_barrier(mem_flags::mem_threadgroup);", lds_bytes.max(4), lds_bytes.max(4)).unwrap();
    }
    if plan.per_lane { source.push_str("if(!live) return;\n"); }
    let dispatcher = program
        .iter()
        .any(|i| i.branch_target().is_some() || rdna::pcflow::is_pc_op(i));
    let shared = !plan.per_lane && wave64 && total > 64 && dispatcher;
    source.push_str("bool enabled=true;\n");
    plan.declare(&mut source);
    let mut bodies = Vec::new();
    for (k, i) in program.iter().enumerate() {
        let body = if let Some(body) = plan.instruction(k, i) {
            body
        } else if i.enc == Enc::Mimg {
            let index = images
                .iter()
                .position(|binding| binding.pc == i.pc)
                .unwrap_or(0);
            image::emit(i, index, images.get(index).is_some_and(|b| b.dynamic()))?
        } else {
            instruction_mode(i, lds_bytes.max(4), wave64, indirect, plan.per_lane, plan.lane_votes)?
        };
        let body = if plan.per_lane {
            // The VGPR lane index still belongs to the guest workgroup. EXEC
            // and the mask results of compares hold only this invocation's bit.
            body.replace("s[126+lane/32]>>(lane%32)", "s[126]")
                .replace("((s[126+from/32]>>(from%32))&1u)", "((ballot((s[126]&1u)!=0u)>>(from&31u))&1u)")
                .replace("s[126+lane/32]>>from", "ballot((s[126]&1u)!=0u)>>from")
                .replace("c>>(lane%32)", "c")
                .replace("s[106+lane/32]>>(lane%32)", "s[106]")
        } else { body };
        let collective = body.contains("wave_or(")
            || body.contains("wave_ballot(")
            || body.contains("wave_read(")
            || body.contains("threadgroup_barrier(");
        let body = if i.is_endpgm() {
            "if(enabled) pc=~0u;".into()
        } else if shared && !collective {
            format!("if(enabled) {{ {body} }}")
        } else {
            body
        };
        if body.contains("invalid_operand_") {
            return Err(unsupported(i));
        }
        bodies.push(body);
    }
    source.push_str(registers::PROGRAM);
    let shared_args = shared.then_some(("64", "group_size.x/64"));
    if !flow::structured(&mut source, &program, &bodies, shared_args) {
        if shared {
            source.push_str("uint pc=0; while(true) { if(lane==0) wave_pcs[tid/64]=pc; threadgroup_barrier(mem_flags::mem_threadgroup); uint step=~0u; for(uint j=0;j<group_size.x/64;j++) step=min(step,wave_pcs[j]); threadgroup_barrier(mem_flags::mem_threadgroup); if(step==~0u)return; enabled=pc==step; switch(step) {\n");
        } else {
            source.push_str("uint pc=0; while(pc!=~0u) { switch(pc) {\n");
        }
        for (i, body) in program.iter().zip(&bodies) {
            writeln!(
                source,
                "case {}: {{ if(enabled) pc={}u; {body} break; }}",
                i.pc,
                i.pc + 4 * i.len as u32
            )
            .unwrap();
        }
        source.push_str("default: return; } }\n");
    }
    source.push_str("}\n");
    registers::lower(&mut source, register_start);
    Ok(Msl {
        source,
        images,
        entry: "rdna_main",
        simd_width: 32,
        wave_width: if wave64 { 64 } else { 32 },
        lds_bytes,
        scratch_bytes_per_lane: scratch_requirement(&program, indirect),
    })
}

fn instruction(i: &Inst, lds: u32, wave64: bool, indirect: bool) -> Result<String, Unsupported> {
    instruction_mode(i, lds, wave64, indirect, false, false)
}

fn instruction_mode(i: &Inst, lds: u32, wave64: bool, indirect: bool, per_lane: bool, lane_votes: bool) -> Result<String, Unsupported> {
    let n = i.base_name().ok_or_else(|| unsupported(i))?;
    if i.ext != Ext::None && !matches!(i.ext, Ext::Dpp16(_) | Ext::Dpp8(_, _) | Ext::Sdwa(_)) {
        return Err(unsupported(i));
    }
    let op = |o| operand(i, o);
    let d = i.vdst();
    let active = " (enabled && ((s[126+lane/32]>>(lane%32))&1u))";
    let body = match i.enc {
        Enc::Sopp => match n {
            "s_endpgm" | "s_endpgm_saved" => "return;".into(),
            // The shared RDNA emulator treats traps as a no-op.
            "s_waitcnt" | "s_waitcnt_depctr" | "s_nop" | "s_clause" | "s_code_end" | "s_inst_prefetch" | "s_trap" => {
                String::new()
            }
            "s_barrier" => {
                "threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);".into()
            }
            _ if i.is_debug_branch() => String::new(),
            _ => {
                let target = i.branch_target().ok_or_else(|| unsupported(i))?;
                let cond = match n {
                    "s_branch" => "true",
                    "s_cbranch_scc0" => "!scc",
                    "s_cbranch_scc1" => "scc",
                    "s_cbranch_execz" => "(s[126]|s[127])==0",
                    "s_cbranch_execnz" => "(s[126]|s[127])!=0",
                    "s_cbranch_vccz" => "(s[106]|s[107])==0",
                    "s_cbranch_vccnz" => "(s[106]|s[107])!=0",
                    _ => return Err(unsupported(i)),
                };
                let vote;
                let cond = if lane_votes && (n.contains("exec") || n.contains("vcc")) {
                    if n.ends_with("nz") {
                        vote = format!("simd_any({cond})");
                    } else {
                        vote = format!("simd_all({cond})");
                    }
                    &vote
                } else { cond };
                format!("if ({cond}) pc={target}u;")
            }
        },
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => {
            let mut body = scalar(i, n)?;
            if per_lane && matches!(i.enc, Enc::Sop1 | Enc::Sop2 | Enc::Sopk)
                && (i.sdst() >= 126 || i.sdst() == 125 && n.ends_with("64") || n.contains("saveexec"))
            {
                body.push_str("s[126]&=1u;s[127]=0u;");
            }
            return Ok(body);
        }
        Enc::Scratch => return scratch(i, n, active, indirect),
        Enc::Mubuf | Enc::Mtbuf => {
            let formatted = n.contains("_format_");
            let (load, suffix) = if formatted {
                (n.contains("_load_"), "")
            } else if let Some(s) = n.strip_prefix("buffer_load_dword") {
                (true, s)
            } else if let Some(s) = n.strip_prefix("buffer_store_dword") {
                (false, s)
            } else if n == "buffer_load_ushort" {
                (true, "")
            } else if matches!(
                n,
                "buffer_store_byte"
                    | "buffer_store_short"
                    | "buffer_atomic_add"
                    | "buffer_atomic_sub"
                    | "buffer_atomic_or"
                    | "buffer_atomic_umax"
            ) {
                (false, "")
            } else {
                return Err(unsupported(i));
            };
            let width = match n {
                "buffer_store_byte" => 1,
                "buffer_store_short" | "buffer_load_ushort" => 2,
                _ => 4,
            };
            let count = match suffix {
                "" => 1,
                "x2" => 2,
                "x3" => 3,
                "x4" => 4,
                _ => return Err(unsupported(i)),
            };
            let r = i.buf_srsrc();
            let va = i.buf_vaddr();
            let soff = op(i.buf_soffset());
            let idx = if i.buf_idxen() {
                format!("v[{va}]")
            } else {
                "0u".into()
            };
            let off = if i.buf_offen() {
                format!("v[{}]", va + u16::from(i.buf_idxen()))
            } else {
                "0u".into()
            };
            let mut s = format!(
                "if ({active}) {{ uint idx={idx}+(((s[{}]>>23)&1u)*lane); uint stride=(s[{}]>>16)&16383u; ulong off=uint({off}+{}u); uint soff={soff}; ulong base=ulong(s[{r}])|(ulong(s[{}]&65535u)<<32); ulong addr=base+ulong(idx)*stride+off+soff;",
                r + 3,
                r + 1,
                i.buf_offset(),
                r + 1
            );
            if formatted {
                s += &formatted_buffer(i, n, r, d)?;
                s.push('}');
                return Ok(s);
            }
            for k in 0..count {
                let ok = format!(
                    "within(s[{}],stride,s[{}],idx,off+{}u,soff,{width}u)",
                    r + 3,
                    r + 2,
                    k * 4
                );
                let reg = d + k;
                let addr = format!("addr+{}u", k * 4);
                if n.starts_with("buffer_atomic_") {
                    let op = n.trim_start_matches("buffer_atomic_");
                    let call = if op == "sub" {
                        format!("atomic_add_word(regions,{addr},0u-v[{reg}])")
                    } else {
                        format!("atomic_{op}_word(regions,{addr},v[{reg}])")
                    };
                    if i.glc() {
                        write!(s, "v[{reg}]={ok}?{call}:0u;").unwrap();
                    } else {
                        write!(s, "if({ok}) {call};").unwrap();
                    }
                } else if n == "buffer_load_ushort" {
                    write!(s, "v[{reg}]={ok}?load_ushort(regions,{addr}):0u;").unwrap();
                } else if load {
                    write!(s, "v[{reg}]={ok}?load_word(regions,{addr}):0u;").unwrap();
                } else {
                    write!(s, "if({ok}) store_word(regions,{addr},v[{reg}],{width}u);").unwrap();
                }
            }
            s.push('}');
            s
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => return vector(i, n, wave64, per_lane),
        Enc::Vop3p => return packed(i, n),
        Enc::Global => {
            let (load, suffix) = if let Some(suffix) = n.strip_prefix("global_load_dword") {
                (true, suffix)
            } else if let Some(suffix) = n.strip_prefix("global_store_dword") {
                (false, suffix)
            } else {
                return Err(unsupported(i));
            };
            let count = match suffix {
                "" => 1,
                "x2" => 2,
                "x3" => 3,
                "x4" => 4,
                _ => return Err(unsupported(i)),
            };
            let sa = i.flat_saddr();
            let va = i.flat_addr();
            let data = i.flat_data();
            let base = if sa < 106 {
                format!("(ulong(s[{sa}])|(ulong(s[{}])<<32))+ulong(v[{va}])", sa + 1)
            } else {
                if va == 255 {
                    return Err(unsupported(i));
                }
                format!("ulong(v[{va}])|(ulong(v[{}])<<32)", va + 1)
            };
            let first = if load { d } else { data };
            if first + count > 256 {
                return Err(unsupported(i));
            }
            let mut body = format!(
                "if({active}) {{ ulong addr=({base})+ulong(long({}));",
                i.flat_offset()
            );
            // Read every source address before replacing overlapping VGPRs.
            for k in 0..count {
                if load {
                    write!(body, "uint word{k}=load_word(regions,addr+{}ul);", k * 4).unwrap();
                } else {
                    write!(
                        body,
                        "store_word(regions,addr+{}ul,v[{}],4u);",
                        k * 4,
                        data + k
                    )
                    .unwrap();
                }
            }
            if load {
                for k in 0..count {
                    write!(body, "v[{}]=word{k};", d + k).unwrap();
                }
            }
            body.push('}');
            body
        }
        Enc::Smem => {
            let r = i.smem_sbase();
            let d = i.sdst();
            let (buffer, suffix) = if let Some(s) = n.strip_prefix("s_load_dword") {
                (false, s)
            } else if let Some(s) = n.strip_prefix("s_buffer_load_dword") {
                (true, s)
            } else {
                return Err(unsupported(i));
            };
            let count = match suffix {
                "" => 1,
                "x2" => 2,
                "x4" => 4,
                "x8" => 8,
                "x16" => 16,
                _ => return Err(unsupported(i)),
            };
            let mut s = format!(
                "ulong base=ulong(s[{r}])|(ulong(s[{}]&65535u)<<32); ulong off=ulong(long({})+long({})) & ~3ul;",
                r + 1,
                i.smem_offset(),
                op(i.smem_soffset())
            );
            if buffer {
                write!(
                    s,
                    "ulong limit=ulong(s[{}])*max(1u,(s[{}]>>16)&16383u);",
                    r + 2,
                    r + 1
                )
                .unwrap();
            }
            for k in 0..count {
                let expr = if buffer {
                    format!(
                        "off+{}ul<=limit?load_word(regions,base+off+{}ul):0u",
                        4 * k + 4,
                        4 * k
                    )
                } else {
                    format!("load_word(regions,base+off+{}ul)", 4 * k)
                };
                write!(s, "uint tmp{k}={expr};").unwrap();
            }
            for k in 0..count {
                if d + k != 125 {
                    write!(s, "s[{}]=tmp{k};", d + k).unwrap();
                }
            }
            s
        }
        Enc::Ds if !i.ds_gds() => {
            let off = i.ds_offset0() | (i.ds_offset1() << 8);
            let addr = i.ds_addr();
            let data = i.ds_data0();
            if n == "ds_swizzle_b32" || n == "ds_bpermute_b32" {
                let (src, index) = if n == "ds_bpermute_b32" {
                    (data, format!("((v[{addr}]+{off}u)/4u)&31u"))
                } else {
                    let index = if off & 0xc000 == 0xc000 {
                        let mut by = (off >> 5) & 31;
                        if off & 0x400 != 0 {
                            by = (32 - by) & 31;
                        }
                        let keep = off & 31;
                        format!("(((lane+{by}u)&31u&~{keep}u)|(lane&{keep}u))")
                    } else if off & 0x8000 != 0 {
                        format!("(lane&~3u)|(({off}u>>(2u*(lane&3u)))&3u)")
                    } else {
                        format!(
                            "((lane&{}u)|{}u)^{}u",
                            off & 31,
                            (off >> 5) & 31,
                            (off >> 10) & 31
                        )
                    };
                    (addr, index)
                };
                format!(
                    "uint from=({index})&31u; uint value=simd_shuffle(v[{src}],ushort(from)); if({active}) v[{d}]=((s[126+lane/32]>>from)&1u)?value:0u;"
                )
            } else if matches!(n, "ds_add_u32" | "ds_and_b32") {
                let op = if n == "ds_add_u32" { "add" } else { "and" };
                let mut s = format!(
                    "if({active}) {{ uint addr=v[{addr}]+{off}u; if((addr&3u)==0u && ulong(addr)+4ul<={lds}ul) atomic_fetch_{op}_explicit((threadgroup atomic_uint*)(lds+addr),v[{data}],memory_order_relaxed); }}"
                );
                s.push_str(if per_lane {
                    ""
                } else if wave64 {
                    "threadgroup_barrier(mem_flags::mem_threadgroup);"
                } else {
                    "simdgroup_barrier(mem_flags::mem_threadgroup);"
                });
                s
            } else if matches!(
                n,
                "ds_read2_b32"
                    | "ds_read2_b64"
                    | "ds_read2st64_b32"
                    | "ds_read2st64_b64"
                    | "ds_write2_b32"
                    | "ds_write2_b64"
                    | "ds_write2st64_b32"
                    | "ds_write2st64_b64"
            ) {
                let count = if n.ends_with("b64") { 2 } else { 1 };
                let stride = count * 4 * if n.contains("st64") { 64 } else { 1 };
                let mut s = format!("if({active}) {{ uint addr=v[{addr}];");
                for (part, (offset, data)) in
                    [(i.ds_offset0(), data), (i.ds_offset1(), i.ds_data1())]
                        .into_iter()
                        .enumerate()
                {
                    for k in 0..count {
                        let offset = offset * stride + 4 * k;
                        if n.starts_with("ds_read") {
                            write!(
                                s,
                                "v[{}]=lds_read(lds,addr+{offset}u,{lds}u);",
                                d + part as u16 * count as u16 + k as u16
                            )
                            .unwrap();
                        } else {
                            write!(
                                s,
                                "lds_write(lds,addr+{offset}u,{lds}u,v[{}]);",
                                data + k as u16
                            )
                            .unwrap();
                        }
                    }
                }
                s.push('}');
                s.push_str(if per_lane {
                    ""
                } else if wave64 {
                    "threadgroup_barrier(mem_flags::mem_threadgroup);"
                } else {
                    "simdgroup_barrier(mem_flags::mem_threadgroup);"
                });
                s
            } else {
                let (load, suffix) = if let Some(s) = n.strip_prefix("ds_read_b") {
                    (true, s)
                } else if let Some(s) = n.strip_prefix("ds_write_b") {
                    (false, s)
                } else if n == "ds_read_addtid_b32" {
                    (true, "32")
                } else if n == "ds_write_addtid_b32" {
                    (false, "32")
                } else {
                    return Err(unsupported(i));
                };
                let count = match suffix {
                    "32" => 1,
                    "64" => 2,
                    "96" => 3,
                    "128" => 4,
                    _ => return Err(unsupported(i)),
                };
                let mut s = if n.ends_with("addtid_b32") {
                    format!("if({active}) {{ uint addr=s[124]+lane*4u+{off}u;")
                } else {
                    format!("if({active}) {{ uint addr=v[{addr}]+{off}u;")
                };
                for k in 0..count {
                    if load {
                        write!(s, "v[{}]=lds_read(lds,addr+{}u,{lds}u);", d + k, k * 4).unwrap();
                    } else {
                        write!(s, "lds_write(lds,addr+{}u,{lds}u,v[{}]);", k * 4, data + k)
                            .unwrap();
                    }
                }
                s.push('}');
                s.push_str(if per_lane {
                    ""
                } else if wave64 {
                    "threadgroup_barrier(mem_flags::mem_threadgroup);"
                } else {
                    "simdgroup_barrier(mem_flags::mem_threadgroup);"
                });
                s
            }
        }
        _ => return Err(unsupported(i)),
    };
    Ok(body)
}

fn cmp(name: &str, a: &str, b: &str, float: bool) -> Option<String> {
    let un = format!("(isnan({a})||isnan({b}))");
    Some(match name {
        "f" => "false".into(),
        "t" | "tru" => "true".into(),
        "lt" => format!("{a}<{b}"),
        "le" => format!("{a}<={b}"),
        "gt" => format!("{a}>{b}"),
        "ge" => format!("{a}>={b}"),
        "eq" => format!("{a}=={b}"),
        "ne" | "neq" => format!("{a}!={b}"),
        "lg" if float => format!("!{un}&&{a}!={b}"),
        "lg" => format!("{a}!={b}"),
        "o" if float => format!("!{un}"),
        "u" if float => un,
        "nlg" if float => format!("({un}||{a}=={b})"),
        "nge" if float => format!("!({a}>={b})"),
        "ngt" if float => format!("!({a}>{b})"),
        "nle" if float => format!("!({a}<={b})"),
        "nlt" if float => format!("!({a}<{b})"),
        _ => return None,
    })
}

fn scalar(i: &Inst, n: &str) -> Result<String, Unsupported> {
    let d = i.sdst();
    let wide = n.ends_with("64");
    let value = |op| {
        let a = operand(i, op);
        if !wide {
            a
        } else if op == 125 {
            "0ul".into()
        } else if op < 127 {
            format!("(ulong({a})|(ulong(s[{}])<<32))", op + 1)
        } else if (193..=208).contains(&op) {
            format!("ulong(long(int({a})))")
        } else {
            format!("ulong({a})")
        }
    };
    let a = value(i.ssrc0());
    let b = if wide && (n.starts_with("s_lsh") || n.starts_with("s_ashr")) {
        operand(i, i.ssrc1())
    } else {
        value(i.ssrc1())
    };
    let ty = if wide { "ulong" } else { "uint" };
    let mut prefix = format!("{ty} a={a}; {ty} b={b};");
    let put = |expr: &str, flag: &str| {
        let mut s = format!("{ty} r={expr};");
        if !flag.is_empty() {
            write!(s, "scc={flag};").unwrap();
        }
        if d != 125 {
            write!(s, "s[{d}]=uint(r);").unwrap();
        }
        if wide && !n.contains("_i32_") && d < 127 && d + 1 != 125 {
            write!(s, "s[{}]=uint(r>>32);", d + 1).unwrap();
        }
        s
    };
    let body = match i.enc {
        Enc::Sop1 => {
            prefix = format!("{ty} a={a};");
            if let Some((stem, _)) = n.split_once("_saveexec_") {
                let old = if wide {
                    "(ulong(s[126])|(ulong(s[127])<<32))"
                } else {
                    "s[126]"
                };
                let expr = logic(stem.strip_prefix("s_").unwrap_or(""), "a", "e")
                    .ok_or_else(|| unsupported(i))?;
                format!(
                    "{ty} e={old}; {ty} next={expr}; {} s[126]=uint(next); {} scc=next!=0;",
                    put("e", ""),
                    if wide { "s[127]=uint(next>>32);" } else { "" }
                )
            } else {
                match n {
                    "s_mov_b32" | "s_mov_b64" => put("a", ""),
                    "s_getpc_b64" => {
                        put(&format!("code_base+{}ul", i.pc + 4 * u32::from(i.len)), "")
                    }
                    "s_bitset0_b32" => put(&format!("s[{d}]&~(1u<<(a&31u))"), ""),
                    "s_bitset1_b32" => put(&format!("s[{d}]|(1u<<(a&31u))"), ""),
                    "s_movrels_b32" if i.ssrc0() < 128 => {
                        put(&format!("s[min({}u+s[124],127u)]", i.ssrc0()), "")
                    }
                    "s_movreld_b32" => {
                        format!("uint dst={d}u+s[124]; if(dst<128u && dst!=125u) s[dst]=a;")
                    }
                    "s_cmov_b32" | "s_cmov_b64" => format!("if(scc){{{}}}", put("a", "")),
                    "s_not_b32" | "s_not_b64" => put("~a", "r!=0"),
                    "s_wqm_b32" | "s_wqm_b64" => put("whole_quad_mask(a)", "r!=0"),
                    "s_brev_b32" | "s_brev_b64" => put("reverse_bits(a)", ""),
                    "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => put("popcount(a)", "r!=0"),
                    "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => put("popcount(~a)", "r!=0"),
                    "s_ff1_i32_b32" | "s_ff1_i32_b64" => put("a?ctz(a):~0u", ""),
                    "s_ff0_i32_b32" | "s_ff0_i32_b64" => put("~a?ctz(~a):~0u", ""),
                    "s_flbit_i32_b32" | "s_flbit_i32_b64" => put("a?clz(a):~0u", ""),
                    "s_sext_i32_i8" => put("uint(int(char(a)))", ""),
                    "s_sext_i32_i16" => put("uint(int(short(a)))", ""),
                    "s_abs_i32" => put("abs(int(a))", "r!=0"),
                    _ => return Err(unsupported(i)),
                }
            }
        }
        Enc::Sop2 => {
            let stem = n
                .strip_prefix("s_")
                .unwrap()
                .rsplit_once('_')
                .map(|x| x.0)
                .unwrap_or("");
            if let Some(expr) = logic(stem, "a", "b") {
                put(&expr, "r!=0")
            } else {
                match n {
                    "s_add_u32" => put("a+b", "r<a"),
                    "s_sub_u32" => put("a-b", "a<b"),
                    "s_add_i32" => put("a+b", "((~(a^b)&(a^r))>>31)!=0"),
                    "s_sub_i32" => put("a-b", "(((a^b)&(a^r))>>31)!=0"),
                    "s_addc_u32" => put("a+b+uint(scc)", "ulong(a)+b+uint(scc)>0xfffffffful"),
                    "s_subb_u32" => put("a-b-uint(scc)", "ulong(a)<ulong(b)+uint(scc)"),
                    "s_cselect_b32" | "s_cselect_b64" => put("scc?a:b", ""),
                    "s_lshl_b32" => put("a<<(b&31u)", "r!=0"),
                    "s_lshr_b32" => put("a>>(b&31u)", "r!=0"),
                    "s_ashr_i32" => put("uint(int(a)>>(b&31u))", "r!=0"),
                    "s_lshl_b64" => put("a<<(b&63ul)", "r!=0"),
                    "s_lshr_b64" => put("a>>(b&63ul)", "r!=0"),
                    "s_bfe_u32" => put(
                        "((b>>16)&127u)>=32u ? a>>(b&31u) : bfe(a,b,b>>16,false)",
                        "r!=0",
                    ),
                    "s_bfe_i32" => put(
                        "((b>>16)&127u)>=32u ? uint(int(a)>>(b&31u)) : bfe(a,b,b>>16,true)",
                        "r!=0",
                    ),
                    "s_lshl1_add_u32" | "s_lshl2_add_u32" | "s_lshl3_add_u32"
                    | "s_lshl4_add_u32" => {
                        let shift = n.as_bytes()[6] - b'0';
                        put(
                            &format!("(a<<{shift})+b"),
                            &format!("((ulong(a)<<{shift})+b)>>32!=0"),
                        )
                    }
                    "s_mul_i32" => put("a*b", ""),
                    "s_mul_hi_u32" => put("uint((ulong(a)*b)>>32)", ""),
                    "s_min_u32" => put("min(a,b)", "a<b"),
                    "s_max_u32" => put("max(a,b)", "a>b"),
                    "s_min_i32" => put("uint(min(int(a),int(b)))", "int(a)<int(b)"),
                    "s_max_i32" => put("uint(max(int(a),int(b)))", "int(a)>int(b)"),
                    "s_bfm_b64" => put("((1ul<<(a&63ul))-1ul)<<(b&63ul)", ""),
                    "s_bfm_b32" => put("((1u<<(a&31u))-1u)<<(b&31u)", ""),
                    "s_pack_ll_b32_b16" => put("(a&65535u)|(b<<16)", ""),
                    "s_pack_lh_b32_b16" => put("(a&65535u)|(b&0xffff0000u)", ""),
                    "s_pack_hh_b32_b16" => put("(a>>16)|(b&0xffff0000u)", ""),
                    _ => return Err(unsupported(i)),
                }
            }
        }
        Enc::Sopc => {
            if n.starts_with("s_bitcmp") {
                let b = operand(i, i.ssrc1());
                let expected = if n.starts_with("s_bitcmp1") { 1 } else { 0 };
                return Ok(format!(
                    "{ty} a={a}; uint b={b}; scc=((a>>(b&{}u))&1u)=={expected}u;",
                    if wide { 63 } else { 31 }
                ));
            }
            let (c, ty) = n
                .strip_prefix("s_cmp_")
                .and_then(|s| s.rsplit_once('_'))
                .ok_or_else(|| unsupported(i))?;
            let (a, b) = if ty == "i32" {
                ("int(a)", "int(b)")
            } else {
                ("a", "b")
            };
            format!(
                "scc={};",
                cmp(c, a, b, false).ok_or_else(|| unsupported(i))?
            )
        }
        Enc::Sopk => {
            let imm = i.simm16() as i16 as i32 as u32;
            prefix = format!("uint a=s[{d}],b={imm}u;");
            match n {
                "s_movk_i32" => put("b", ""),
                "s_cmovk_i32" => format!("if(scc){{{}}}", put("b", "")),
                "s_addk_i32" => put("a+b", "((~(a^b)&(a^r))>>31)!=0"),
                "s_mulk_i32" => put("a*b", ""),
                "s_getreg_b32" => put("0u", ""),
                "s_waitcnt_vscnt" | "s_waitcnt_vmcnt" | "s_waitcnt_lgkmcnt" => {
                    return Ok(String::new());
                }
                _ if n.starts_with("s_cmpk_") => {
                    let (c, t) = n[7..].rsplit_once('_').ok_or_else(|| unsupported(i))?;
                    let (a, b) = if t == "i32" {
                        ("int(a)", "int(b)")
                    } else {
                        prefix = format!("uint a=s[{d}],b={}u;", i.simm16());
                        ("a", "b")
                    };
                    format!(
                        "scc={};",
                        cmp(c, a, b, false).ok_or_else(|| unsupported(i))?
                    )
                }
                _ => return Err(unsupported(i)),
            }
        }
        _ => return Err(unsupported(i)),
    };
    Ok(prefix + &body)
}
fn logic(stem: &str, a: &str, b: &str) -> Option<String> {
    Some(match stem {
        "and" => format!("{a}&{b}"),
        "or" => format!("{a}|{b}"),
        "xor" => format!("{a}^{b}"),
        "andn2" => format!("{a}&~{b}"),
        "orn2" => format!("{a}|~{b}"),
        "andn1" => format!("~{a}&{b}"),
        "orn1" => format!("~{a}|{b}"),
        "nand" => format!("~({a}&{b})"),
        "nor" => format!("~({a}|{b})"),
        "xnor" => format!("~({a}^{b})"),
        _ => return None,
    })
}

fn vector(i: &Inst, n: &str, wave64: bool, per_lane: bool) -> Result<String, Unsupported> {
    let d = i.vdst();
    let mut active = " (enabled && ((s[126+lane/32]>>(lane%32))&1u))".to_string();
    let v3 = i.enc == Enc::Vop3;
    let sdwa = match i.ext {
        Ext::Sdwa(ext) => Some(ext),
        _ => None,
    };
    if let Some(ext) = sdwa {
        // Half-width comparisons also need the special inline f16 operands.
        if i.enc == Enc::Vopc && n.ends_with("16") {
            return Err(unsupported(i));
        }
        // The dedicated half, lane, conversion and carry emitters have their
        // own destination semantics. Keep those forms unsupported.
        if !matches!(i.enc, Enc::Vopc)
            && !matches!(
                n,
                "v_add_u32"
                    | "v_add_nc_u32"
                    | "v_sub_u32"
                    | "v_sub_nc_u32"
                    | "v_subrev_u32"
                    | "v_subrev_nc_u32"
                    | "v_add_i32"
                    | "v_add_nc_i32"
                    | "v_sub_i32"
                    | "v_sub_nc_i32"
                    | "v_add_f32"
                    | "v_sub_f32"
                    | "v_subrev_f32"
                    | "v_mul_f32"
                    | "v_mul_u32_u24"
                    | "v_min_f32"
                    | "v_max_f32"
                    | "v_trunc_f32"
                    | "v_cvt_f32_u32"
                    | "v_cvt_f32_f16"
                    | "v_cvt_f16_f32"
                    | "v_cvt_u32_f32"
                    | "v_sqrt_f32"
                    | "v_rcp_f32"
                    | "v_exp_f32"
                    | "v_floor_f32"
                    | "v_fract_f32"
                    | "v_ceil_f32"
                    | "v_rsq_f32"
                    | "v_min_u32"
                    | "v_log_f32"
                    | "v_max_u32"
                    | "v_mov_b32"
                    | "v_cndmask_b32"
                    | "v_lshlrev_b32"
                    | "v_lshrrev_b32"
                    | "v_ashrrev_i32"
                    | "v_and_b32"
                    | "v_or_b32"
                    | "v_xor_b32"
            )
        {
            return Err(unsupported(i));
        }
        if (ext >> 16) & 7 == 7
            || (i.enc != Enc::Vop1 && (ext >> 24) & 7 == 7)
            || (i.enc != Enc::Vopc && ((ext >> 8) & 7 == 7 || (ext >> 11) & 3 == 3))
        {
            return Err(unsupported(i));
        }
    }
    let clamp =
        v3 && i.vop3_clamp() || sdwa.is_some_and(|ext| i.enc != Enc::Vopc && ext & (1 << 13) != 0);
    let abs = if let Some(ext) = sdwa {
        (ext >> 21) & 1 | ((ext >> 29) & 1) << 1
    } else if v3 && !i.is_vop3b() {
        i.vop3_abs()
    } else {
        0
    };
    let neg = if let Some(ext) = sdwa {
        (ext >> 20) & 1 | ((ext >> 28) & 1) << 1
    } else if v3 {
        i.vop3_neg()
    } else {
        0
    };
    let omod = if let Some(ext) = sdwa {
        if i.enc == Enc::Vopc {
            0
        } else {
            (ext >> 14) & 3
        }
    } else if v3 {
        i.vop3_omod()
    } else {
        0
    };
    let mut dpp_setup = String::new();
    if let Ext::Dpp16(ext) = i.ext {
        let ctrl = (ext >> 8) & 511;
        let n = ctrl & 15;
        let (index, valid) = match ctrl {
            0..=255 => (
                format!("(lane&~3u)|(({ctrl}u>>(2*(lane&3u)))&3u)"),
                "true".into(),
            ),
            0x101..=0x10f => (format!("lane+{n}u"), format!("(lane&15u)+{n}u<16u")),
            0x111..=0x11f => (format!("lane-{n}u"), format!("(lane&15u)>={n}u")),
            0x121..=0x12f => (format!("(lane&~15u)|((lane+16u-{n}u)&15u)"), "true".into()),
            0x140 => ("(lane^15u)".into(), "true".into()),
            0x141 => ("(lane^7u)".into(), "true".into()),
            0x150..=0x15f => (format!("(lane&~15u)|{n}u"), "true".into()),
            0x160..=0x16f => (format!("lane^{n}u"), "true".into()),
            _ => return Err(unsupported(i)),
        };
        let fetch_inactive = ext >> 18 & 1 != 0;
        let bound = ext >> 19 & 1 != 0;
        // DPP quad and row controls never read another SIMD group.
        let read = if per_lane {
            format!("lane_fetch(v[{}],from&31u)", ext & 255)
        } else {
            format!("simd_shuffle(v[{}],ushort(from&31u))", ext & 255)
        };
        let mask = if wave64 { 63 } else { 31 };
        write!(dpp_setup, "uint from=({index})&{mask}u;").unwrap();
        let source_exec = if per_lane && !fetch_inactive {
            // Vote before applying the destination's bounds condition. A lane
            // whose destination is out of range can still supply another lane.
            dpp_setup.push_str("uint source_exec=ballot((s[126]&1u)!=0u);");
            "((source_exec>>(from&31u))&1u)"
        } else {
            "((s[126+from/32]>>(from%32))&1u)"
        };
        write!(dpp_setup, " bool valid=({valid}) && ({fetch_inactive}||{source_exec}); uint shuffled={read}; uint dpp_src=valid?shuffled:0u;").unwrap();
        active = format!(
            "({active} && (({}u>>(lane/16))&1u) && (({}u>>((lane%16)/4))&1u) && ({}||valid))",
            ext >> 28,
            (ext >> 24) & 15,
            bound
        );
        if ext & 0x00f00000 != 0 {
            return Err(unsupported(i));
        }
    } else if matches!(i.ext, Ext::Dpp8(..)) {
        return Err(unsupported(i));
    }
    let src = |k| {
        if let Some(ext) = sdwa {
            let raw = if k == 0 {
                (ext & 255) as u16
            } else {
                i.src(1) - 256
            };
            let shift = if k == 0 { 16 } else { 24 };
            let op = if ext & (1 << (shift + 7)) != 0 {
                raw
            } else {
                raw + 256
            };
            let value = operand(i, op);
            format!(
                "sdwa_select({value},{}u,{})",
                (ext >> shift) & 7,
                ext & (1 << (shift + 3)) != 0
            )
        } else if k == 0 && !dpp_setup.is_empty() {
            "dpp_src".into()
        } else {
            operand(i, i.src(k))
        }
    };
    let args = |count: usize| {
        dpp_setup.clone()
            + &(0..count)
                .map(|k| format!("uint {}={};", ["a", "b", "c"][k], src(k)))
                .collect::<String>()
    };
    if !n.starts_with("v_cmp") && n.ends_with("16") && n != "v_sad_u16" && n != "v_cvt_f32_f16" {
        if i.ext != Ext::None {
            return Err(unsupported(i));
        }
        return half_vector(i, n, &active);
    }
    if matches!(n, "v_permlane16_b32" | "v_permlanex16_b32") {
        let row = if n == "v_permlanex16_b32" {
            "((lane&~15u)^16u)"
        } else {
            "(lane&~15u)"
        };
        let read = if per_lane {
            format!("lane_fetch({},from&31u)", src(0))
        } else {
            format!("simd_shuffle({},ushort(from&31u))", src(0))
        };
        return Ok(format!(
            "uint from={row}|(((lane&8u?{}:{})>>(4*(lane&7u)))&15u); uint result={read}; if({active}) {{ if({}||((s[126+from/32]>>(from%32))&1u)) v[{d}]=result; else if({}) v[{d}]=0u; }}",
            src(2),
            src(1),
            i.vop3_opsel() & 1 != 0,
            i.vop3_opsel() & 2 != 0
        ));
    }
    if v3 && !i.is_vop3b() && i.vop3_opsel() != 0 {
        return Err(unsupported(i));
    }
    if let Some(rest) = n
        .strip_prefix("v_cmpx_")
        .or_else(|| n.strip_prefix("v_cmp_"))
    {
        let (c, t) = rest.rsplit_once('_').ok_or_else(|| unsupported(i))?;
        let (a, b) = match t {
            "f32" | "f16" => ("fa", "fb"),
            "i16" => ("short(a)", "short(b)"),
            "u16" => ("ushort(a)", "ushort(b)"),
            "i32" => ("int(a)", "int(b)"),
            "u32" => ("a", "b"),
            _ => return Err(unsupported(i)),
        };
        let mut prefix = args(2);
        if t == "f32" {
            prefix += &float_args(2, abs, neg);
        }
        if t == "f16" {
            prefix +=
                "float fa=float(as_type<half>(ushort(a))),fb=float(as_type<half>(ushort(b)));";
        }
        let condition = if c == "class" && t == "f32" {
            "class_f32(fa,b)".into()
        } else {
            cmp(c, a, b, t.starts_with("f")).ok_or_else(|| unsupported(i))?
        };
        let dest = if n.starts_with("v_cmpx_") {
            126
        } else if v3 {
            d
        } else {
            i.sdwa_sdst().unwrap_or(106)
        };
        let vote = if per_lane {
            format!("uint({active} && ({condition}))")
        } else if wave64 {
            format!("wave_ballot({active} && ({condition}),exchange,tid)")
        } else {
            format!("ballot({active} && ({condition}))")
        };
        let store = if dest == 125 {
            String::new()
        } else if wave64 {
            format!(
                "if(enabled) {{ s[{dest}]=uint(mask); s[{}]=uint(mask>>32); }}",
                dest + 1
            )
        } else if dest == 126 {
            "s[126]=uint(mask);s[127]=0u;".into()
        } else {
            format!("s[{dest}]=uint(mask);")
        };
        return Ok(format!("{prefix} ulong mask={vote}; {store}"));
    }
    match n {
        "v_nop" | "v_pipeflush" => return Ok(String::new()),
        "v_readfirstlane_b32" | "v_readlane_b32" => {
            let lane = if n == "v_readfirstlane_b32" {
                "s[126]?ctz(s[126]):s[127]?32u+ctz(s[127]):0u".into()
            } else {
                format!("{}&{}u", src(1), if wave64 { 63 } else { 31 })
            };
            let read = if per_lane && n == "v_readfirstlane_b32" {
                src(0)
            } else if per_lane {
                format!("lane_fetch({},({lane})&31u)", src(0))
            } else if wave64 {
                format!("wave_read({},({lane}),exchange,tid)", src(0))
            } else {
                format!("simd_shuffle({},ushort({lane}))", src(0))
            };
            return Ok(format!(
                "uint result={read}; {}",
                if d == 125 {
                    String::new()
                } else {
                    format!("if(enabled) s[{d}]=result;")
                }
            ));
        }
        "v_movrels_b32" if i.src(0) >= 256 => {
            return Ok(format!(
                "if({active})v[{d}]=v[({}u+s[124])&255u];",
                i.src(0) - 256
            ));
        }
        "v_movreld_b32" => return Ok(format!("if({active})v[({d}u+s[124])&255u]={};", src(0))),
        "v_writelane_b32" => {
            return Ok(format!(
                "if(enabled && lane==({}&{}u))v[{d}]={};",
                src(1),
                if wave64 { 63 } else { 31 },
                src(0)
            ));
        }
        _ => {}
    }
    if matches!(
        n,
        "v_add_co_u32"
            | "v_sub_co_u32"
            | "v_subrev_co_u32"
            | "v_addc_co_u32"
            | "v_subb_co_u32"
            | "v_subbrev_co_u32"
    ) {
        let dest = if v3 { i.vop3_sdst() } else { 106 };
        let cin = format!("s[{}+{}]", if v3 { i.src(2) } else { 106 }, if per_lane { "0" } else { "lane/32" });
        let (expr, carry) = match n {
            "v_add_co_u32" => ("ulong(a)+b", "r>>32!=0"),
            "v_addc_co_u32" => ("ulong(a)+b+cin", "r>>32!=0"),
            "v_sub_co_u32" => ("ulong(a)-b", "b>a"),
            "v_subrev_co_u32" => ("ulong(b)-a", "a>b"),
            "v_subb_co_u32" => ("ulong(a)-b-cin", "ulong(b)+cin>a"),
            _ => ("ulong(b)-a-cin", "ulong(a)+cin>b"),
        };
        let uses_cin = matches!(n, "v_addc_co_u32" | "v_subb_co_u32" | "v_subbrev_co_u32");
        let setup = if uses_cin {
            format!("uint cin=({cin}>>{})&1u;", if per_lane { "0" } else { "(lane%32)" })
        } else {
            String::new()
        };
        let out = if clamp {
            if n.contains("sub") {
                "carry?0u:uint(r)"
            } else {
                "carry?~0u:uint(r)"
            }
        } else {
            "uint(r)"
        };
        let store = if dest != 125 {
            if wave64 {
                format!(
                    "if(enabled) {{ s[{dest}]=uint(mask); s[{}]=uint(mask>>32); }}",
                    dest + 1
                )
            } else {
                format!("s[{dest}]=uint(mask);")
            }
        } else {
            String::new()
        };
        let vote = if per_lane {
            format!("uint({active}&&carry)")
        } else if wave64 {
            format!("wave_ballot({active}&&carry,exchange,tid)")
        } else {
            format!("ballot({active}&&carry)")
        };
        return Ok(format!(
            "{}{setup} ulong r={expr}; bool carry={carry}; ulong mask={vote}; if({active})v[{d}]={out}; {store}",
            args(2)
        ));
    }
    if matches!(
        n,
        "v_cvt_i32_f32"
            | "v_cvt_u32_f32"
            | "v_cvt_flr_i32_f32"
            | "v_cvt_rpi_i32_f32"
            | "v_cvt_f16_f32"
    ) {
        let expr = match n {
            "v_cvt_i32_f32" => "uint(int(fa))",
            "v_cvt_u32_f32" => "fa<=0.0f?0u:fa>=4294967296.0f?~0u:uint(fa)",
            "v_cvt_flr_i32_f32" => "uint(int(floor(fa)))",
            "v_cvt_rpi_i32_f32" => "uint(int(floor(fa+0.5f)))",
            _ => {
                if let Some(ext) = sdwa {
                    let mut code = args(1) + &float_args(1, abs, neg);
                    write!(
                        code,
                        "float result=fa*{};",
                        ["1.0f", "2.0f", "4.0f", "0.5f"][omod as usize]
                    )
                    .unwrap();
                    if clamp {
                        code += "result=isnan(result)?0.0f:clamp(result,0.0f,1.0f);";
                    }
                    write!(code, "if({active})v[{d}]=sdwa_write(v[{d}],uint(as_type<ushort>(half(result))),{}u,{}u);", (ext>>8)&7, (ext>>11)&3).unwrap();
                    return Ok(code);
                }
                return Ok(format!(
                    "uint a={}; if({active})v[{d}]=(v[{d}]&0xffff0000u)|uint(as_type<ushort>(half(as_type<float>(a))));",
                    src(0)
                ));
            }
        };
        let value = format!("(isnan(fa)?0u:({expr}))");
        let value = if let Some(ext) = sdwa {
            format!(
                "sdwa_write(v[{d}],{value},{}u,{}u)",
                (ext >> 8) & 7,
                (ext >> 11) & 3
            )
        } else {
            value
        };
        return Ok(format!(
            "{}{} if({active})v[{d}]={value};",
            args(1),
            float_args(1, abs, neg)
        ));
    }
    if n == "v_cvt_pknorm_u16_f32" {
        return Ok(format!(
            "{}{} uint lo=isnan(fa)?0u:uint(rint(clamp(fa,0.0f,1.0f)*65535.0f)); uint hi=isnan(fb)?0u:uint(rint(clamp(fb,0.0f,1.0f)*65535.0f)); if({active})v[{d}]=lo|(hi<<16);",
            args(2),
            float_args(2, abs, neg)
        ));
    }
    if n == "v_cvt_pk_u8_f32" {
        return Ok(format!(
            "{}{} uint sh=(b&3u)*8u; uint q=isnan(fa)?0u:uint(clamp(rint(fa),0.0f,255.0f)); if({active})v[{d}]=(c&~(255u<<sh))|(q<<sh);",
            args(3),
            float_args(1, abs, neg)
        ));
    }
    if matches!(
        n,
        "v_madak_f32" | "v_madmk_f32" | "v_fmaak_f32" | "v_fmamk_f32"
    ) {
        let k = i.lit.ok_or_else(|| unsupported(i))?;
        let expr = match n {
            "v_madak_f32" => "ftz(fa*fb)+fk",
            "v_madmk_f32" => "ftz(fa*fk)+fb",
            "v_fmaak_f32" => "fma(fa,fb,fk)",
            _ => "fma(fa,fk,fb)",
        };
        return Ok(format!(
            "{}{} float fk=ftz(as_type<float>({k}u)); if({active})v[{d}]=as_type<uint>(ftz({expr}));",
            args(2),
            float_args(2, abs, neg)
        ));
    }
    if n == "v_cvt_pkrtz_f16_f32" {
        return Ok(format!(
            "{}{}if({active})v[{d}]=half_rtz(fa)|(half_rtz(fb)<<16);",
            args(2),
            float_args(2, abs, neg)
        ));
    }
    let (count, expr) = match n {
        "v_cvt_f32_ubyte0" => (1, "float((a>>0)&255u)"),
        "v_cvt_f32_ubyte1" => (1, "float((a>>8)&255u)"),
        "v_cvt_f32_ubyte2" => (1, "float((a>>16)&255u)"),
        "v_cvt_f32_ubyte3" => (1, "float((a>>24)&255u)"),
        "v_mul_hi_u32_u24" => (2, "uint((ulong(a&0xffffffu)*(b&0xffffffu))>>32)"),
        "v_mul_hi_i32_i24" => (2, "uint((long(int(a<<8)>>8)*long(int(b<<8)>>8))>>32)"),
        "v_mad_i32_i24" => (3, "uint(int(a<<8)>>8)*uint(int(b<<8)>>8)+c"),
        "v_bfe_u32" => (3, "bfe(a,b,c,false)"),
        "v_bfe_i32" => (3, "bfe(a,b,c,true)"),
        "v_perm_b32" => (3, "perm(a,b,c)"),
        "v_sad_u32" => (3, "max(a,b)-min(a,b)+c"),
        "v_sad_u16" => (
            3,
            "max(a&65535u,b&65535u)-min(a&65535u,b&65535u)+max(a>>16,b>>16)-min(a>>16,b>>16)+c",
        ),
        "v_lerp_u8" => (3, "byte_math(a,b,c,0)"),
        "v_sad_u8" => (3, "byte_math(a,b,c,1)"),
        "v_sad_hi_u8" => (3, "byte_math(a,b,c,2)"),
        "v_msad_u8" => (3, "byte_math(a,b,c,3)"),
        "v_min3_u32" => (3, "min(min(a,b),c)"),
        "v_max3_u32" => (3, "max(max(a,b),c)"),
        "v_med3_u32" => (3, "min(max(a,b),max(min(a,b),c))"),
        "v_min3_i32" => (3, "min(min(int(a),int(b)),int(c))"),
        "v_max3_i32" => (3, "max(max(int(a),int(b)),int(c))"),
        "v_med3_i32" => (3, "min(max(int(a),int(b)),max(min(int(a),int(b)),int(c)))"),
        "v_mov_b32" => (1, "a"),
        "v_not_b32" => (1, "~a"),
        "v_bfrev_b32" => (1, "reverse_bits(a)"),
        "v_ffbh_u32" => (1, "a?clz(a):~0u"),
        "v_ffbl_b32" => (1, "a?ctz(a):~0u"),
        "v_ffbh_i32" => (1, "(a==0||a==~0u)?~0u:clz(int(a)<0?~a:a)"),
        "v_and_b32" => (2, "a&b"),
        "v_or_b32" => (2, "a|b"),
        "v_xor_b32" => (2, "a^b"),
        "v_xnor_b32" => (2, "~(a^b)"),
        "v_lshlrev_b32" => (2, "b<<(a&31u)"),
        "v_lshrrev_b32" => (2, "b>>(a&31u)"),
        "v_ashrrev_i32" => (2, "uint(int(b)>>(a&31u))"),
        "v_add_u32" | "v_add_nc_u32" => (2, if clamp { "add_sat(a,b)" } else { "a+b" }),
        "v_sub_u32" | "v_sub_nc_u32" => (2, if clamp { "sub_sat(a,b)" } else { "a-b" }),
        "v_subrev_u32" | "v_subrev_nc_u32" => (2, if clamp { "sub_sat(b,a)" } else { "b-a" }),
        "v_add_i32" | "v_add_nc_i32" => (
            2,
            if clamp {
                "uint(add_sat(int(a),int(b)))"
            } else {
                "a+b"
            },
        ),
        "v_sub_i32" | "v_sub_nc_i32" => (
            2,
            if clamp {
                "uint(sub_sat(int(a),int(b)))"
            } else {
                "a-b"
            },
        ),
        "v_mul_lo_u32" | "v_mul_lo_i32" => (2, "a*b"),
        "v_mul_hi_u32" => (2, "uint((ulong(a)*b)>>32)"),
        "v_mul_hi_i32" => (2, "uint((long(int(a))*long(int(b)))>>32)"),
        "v_mul_u32_u24" => (2, "(a&0xffffffu)*(b&0xffffffu)"),
        "v_cvt_pk_i16_i32" => (2, "(uint(clamp(int(a),-32768,32767))&65535u)|(uint(clamp(int(b),-32768,32767))<<16)"),
        "v_mul_i32_i24" => (2, "uint(int(a<<8)>>8)*uint(int(b<<8)>>8)"),
        "v_mad_u32_u24" => (3, "(a&0xffffffu)*(b&0xffffffu)+c"),
        "v_min_u32" => (2, "min(a,b)"),
        "v_max_u32" => (2, "max(a,b)"),
        "v_min_i32" => (2, "uint(min(int(a),int(b)))"),
        "v_max_i32" => (2, "uint(max(int(a),int(b)))"),
        "v_add3_u32" => (3, "a+b+c"),
        "v_xad_u32" => (3, "(a^b)+c"),
        "v_lshl_add_u32" => (3, "(a<<(b&31u))+c"),
        "v_add_lshl_u32" => (3, "(a+b)<<(c&31u)"),
        "v_lshl_or_b32" => (3, "(a<<(b&31u))|c"),
        "v_and_or_b32" => (3, "(a&b)|c"),
        "v_or3_b32" => (3, "a|b|c"),
        "v_xor3_b32" => (3, "a^b^c"),
        "v_bfi_b32" => (3, "(a&b)|(~a&c)"),
        "v_bfm_b32" => (2, "((1u<<(a&31u))-1u)<<(b&31u)"),
        "v_bcnt_u32_b32" => (2, "popcount(a)+b"),
        "v_mbcnt_lo_u32_b32" if per_lane && !(129..=208).contains(&i.src(0)) && i.src(0) != 255 =>
            (2, "popcount((a<=1u?0u:a)&(lane>=32?~0u:((1u<<(lane%32))-1u)))+b"),
        "v_mbcnt_hi_u32_b32" if per_lane && !(129..=208).contains(&i.src(0)) && i.src(0) != 255 =>
            (2, "popcount((a<=1u?0u:a)&(lane<32?0u:((1u<<(lane%32))-1u)))+b"),
        "v_mbcnt_lo_u32_b32" => (2, "popcount(a&(lane>=32?~0u:((1u<<(lane%32))-1u)))+b"),
        "v_mbcnt_hi_u32_b32" => (2, "popcount(a&(lane<32?0u:((1u<<(lane%32))-1u)))+b"),
        "v_alignbit_b32" => (3, "uint(((ulong(a)<<32)|b)>>(c&31u))"),
        "v_alignbyte_b32" => (3, "uint(((ulong(a)<<32)|b)>>(8u*(c&3u)))"),
        "v_cndmask_b32" => (
            if v3 { 3 } else { 2 },
            if v3 {
                "((c>>(lane%32))&1u)?b:a"
            } else {
                "((s[106+lane/32]>>(lane%32))&1u)?b:a"
            },
        ),
        "v_cubeid_f32" => (3, "rdna_cube(fa,fb,fc).x"),
        "v_cubesc_f32" => (3, "rdna_cube(fa,fb,fc).y"),
        "v_cubetc_f32" => (3, "rdna_cube(fa,fb,fc).z"),
        "v_cubema_f32" => (3, "rdna_cube(fa,fb,fc).w"),
        "v_add_f32" => (2, "fa+fb"),
        "v_sub_f32" => (2, "fa-fb"),
        "v_subrev_f32" => (2, "fb-fa"),
        "v_mul_f32" => (2, "fa*fb"),
        "v_mul_legacy_f32" => (2, "(fa==0.0f||fb==0.0f)?0.0f:fa*fb"),
        "v_fma_f32" => (3, "fma(fa,fb,fc)"),
        "v_mac_f32" => (2, "ftz(fa*fb)+ftz(as_type<float>(v[DST]))"),
        "v_fmac_f32" => (2, "fma(fa,fb,ftz(as_type<float>(v[DST])))"),
        "v_fract_f32" => (
            1,
            "isnan(fa-floor(fa))?fa-floor(fa):rdna_min(fa-floor(fa),0x1.fffffep-1f)",
        ),
        "v_mad_f32" => (3, "ftz(fa*fb)+fc"),
        "v_min_f32" => (2, "rdna_min(fa,fb)"),
        "v_max_f32" => (2, "rdna_max(fa,fb)"),
        "v_min3_f32" => (3, "rdna_min(rdna_min(fa,fb),fc)"),
        "v_max3_f32" => (3, "rdna_max(rdna_max(fa,fb),fc)"),
        "v_med3_f32" => (
            3,
            "(isnan(fa)||isnan(fb)||isnan(fc))?rdna_min(rdna_min(fa,fb),fc):rdna_max(rdna_min(fa,fb),rdna_min(rdna_max(fa,fb),fc))",
        ),
        "v_rcp_f32" | "v_rcp_iflag_f32" => (1, "1.0f/fa"),
        "v_rsq_f32" => (1, "1.0f/sqrt(fa)"),
        "v_sqrt_f32" => (1, "sqrt(fa)"),
        "v_floor_f32" => (1, "floor(fa)"),
        "v_ceil_f32" => (1, "ceil(fa)"),
        "v_trunc_f32" => (1, "trunc(fa)"),
        "v_rndne_f32" => (1, "rint(fa)"),
        "v_exp_f32" => (1, "exp2(fa)"),
        "v_log_f32" => (1, "log2(fa)"),
        "v_sin_f32" => (1, "sin(fa*6.283185307179586f)"),
        "v_cos_f32" => (1, "cos(fa*6.283185307179586f)"),
        "v_cvt_f32_f16" => (1, "fa"),
        "v_cvt_off_f32_i4" => (1, "float(int(a<<28)>>28)*(1.0f/16.0f)"),
        "v_cvt_f32_i32" => (1, "static_cast<float>(int(a))"),
        "v_cvt_f32_u32" => (1, "static_cast<float>(a)"),
        _ => return Err(unsupported(i)),
    };
    let expr = expr.replace("DST", &d.to_string());
    let mut prefix = args(count);
    if v3 && n == "v_cndmask_b32" && wave64 {
        write!(prefix, "c=s[{}+{}];", i.src(2), if per_lane { "0" } else { "lane/32" }).unwrap();
    }
    let float_result =
        n.ends_with("_f32") || n.starts_with("v_cvt_f32_") || n == "v_cvt_off_f32_i4";
    let write_result = |value: &str| {
        if let Some(ext) = sdwa {
            format!(
                "sdwa_write(v[{d}],{value},{}u,{}u)",
                (ext >> 8) & 7,
                (ext >> 11) & 3
            )
        } else {
            value.to_string()
        }
    };
    if matches!(n, "v_mov_b32" | "v_cndmask_b32") {
        for k in 0..count.min(2) {
            let key = ["a", "b"][k];
            if abs >> k & 1 != 0 {
                write!(prefix, "{key}&=0x7fffffffu;").unwrap();
            }
            if neg >> k & 1 != 0 {
                write!(prefix, "{key}^=0x80000000u;").unwrap();
            }
        }
    }
    if float_result {
        if n == "v_cvt_f32_f16" {
            prefix += "float fa=float(as_type<half>(ushort(a)));";
            if abs & 1 != 0 {
                prefix += "fa=fabs(fa);";
            }
            if neg & 1 != 0 {
                prefix += "fa=-fa;";
            }
        } else {
            prefix += &float_args(count, abs, neg);
        }
        write!(
            prefix,
            "float result=({expr})*{};",
            ["1.0f", "2.0f", "4.0f", "0.5f"][omod as usize]
        )
        .unwrap();
        if clamp {
            prefix += "result=isnan(result)?0.0f:result<0.0f?0.0f:result>1.0f?1.0f:result;";
        }
        write!(
            prefix,
            "if({active})v[{d}]={};",
            write_result("as_type<uint>(ftz(result))")
        )
        .unwrap();
    } else {
        write!(
            prefix,
            "if({active})v[{d}]={};",
            write_result(&format!("uint({expr})"))
        )
        .unwrap();
    }
    Ok(prefix)
}
fn float_args(count: usize, abs: u32, neg: u32) -> String {
    let mut s = String::new();
    for (k, key) in ["a", "b", "c"].into_iter().take(count).enumerate() {
        write!(s, "float f{key}=ftz(as_type<float>({key}));").unwrap();
        if abs >> k & 1 != 0 {
            write!(s, "f{key}=fabs(f{key});").unwrap();
        }
        if neg >> k & 1 != 0 {
            write!(s, "f{key}=-f{key};").unwrap();
        }
    }
    s
}

fn packed(i: &Inst, n: &str) -> Result<String, Unsupported> {
    if matches!(n, "v_fma_mix_f32" | "v_fma_mixlo_f16" | "v_fma_mixhi_f16") {
        let sel = rdna::bits(i.w0, 11, 3);
        let half = rdna::bits(i.w1, 27, 2) | (rdna::bits(i.w0, 14, 1) << 2);
        let abs = rdna::bits(i.w0, 8, 3);
        let neg = rdna::bits(i.w1, 29, 3);
        let mut out = String::new();
        for (k, key) in ["a", "b", "c"].into_iter().enumerate() {
            let op = i.src(k);
            let raw = operand(i, op);
            let value = if (half >> k) & 1 == 0 || (240..=248).contains(&op) {
                format!("as_type<float>({raw})")
            } else {
                format!(
                    "float(as_type<half>(ushort(({raw})>>{}u)))",
                    16 * ((sel >> k) & 1)
                )
            };
            writeln!(out, "float {key}={value};").unwrap();
            if (abs >> k) & 1 != 0 {
                writeln!(out, "{key}=fabs({key});").unwrap();
            }
            if (neg >> k) & 1 != 0 {
                writeln!(out, "{key}=-{key};").unwrap();
            }
        }
        out.push_str("float r=fma(a,b,c);");
        if i.vop3_clamp() {
            out.push_str("r=isnan(r)?0.0f:clamp(r,0.0f,1.0f);");
        }
        let d = i.vdst();
        let result = match n {
            "v_fma_mix_f32" => "as_type<uint>(r)".into(),
            "v_fma_mixlo_f16" => format!("(v[{d}]&0xffff0000u)|uint(as_type<ushort>(half(r)))"),
            _ => format!("(v[{d}]&65535u)|(uint(as_type<ushort>(half(r)))<<16)"),
        };
        writeln!(
            out,
            "if(enabled && ((s[126+lane/32]>>(lane%32))&1u))v[{d}]={result};"
        )
        .unwrap();
        return Ok(out);
    }
    let expr = match n {
        "v_pk_fma_f16" => "fma(a,b,c)",
        "v_pk_add_u16" => "a+b",
        "v_pk_mul_lo_u16" => "a*b",
        "v_pk_max_i16" => "uint(max(short(a),short(b)))",
        "v_pk_add_f16" => "a+b",
        "v_pk_mul_f16" => "a*b",
        "v_pk_min_f16" => "rdna_min(a,b)",
        "v_pk_max_f16" => "rdna_max(a,b)",
        _ => return Err(unsupported(i)),
    };
    let selects = [
        rdna::bits(i.w0, 11, 3),
        rdna::bits(i.w1, 27, 2) | (rdna::bits(i.w0, 14, 1) << 2),
    ];
    let negates = [rdna::bits(i.w1, 29, 3), rdna::bits(i.w0, 8, 3)];
    let mut out = String::from("uint result=0u;");
    for h in 0..2 {
        out.push('{');
        for (k, key) in ["a", "b", "c"]
            .into_iter()
            .take(if n == "v_pk_fma_f16" { 3 } else { 2 })
            .enumerate()
        {
            let op = i.src(k);
            let raw = if (240..=248).contains(&op) {
                format!(
                    "{}u",
                    [
                        0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118
                    ][(op - 240) as usize]
                )
            } else {
                operand(i, op)
            };
            let shift = 16 * ((selects[h] >> k) & 1);
            let neg = if (negates[h] >> k) & 1 != 0 { "-" } else { "" };
            write!(out, "uint raw_{key}=(({raw})>>{shift}u)&65535u;").unwrap();
            if n.ends_with("f16") {
                write!(
                    out,
                    "float {key}={neg}float(as_type<half>(ushort(raw_{key})));"
                )
                .unwrap();
            } else {
                write!(
                    out,
                    "uint {key}=raw_{key}^{}u;",
                    if neg == "-" { 32768 } else { 0 }
                )
                .unwrap();
            }
        }
        write!(
            out,
            "{} r={expr};",
            if n.ends_with("f16") { "float" } else { "uint" }
        )
        .unwrap();
        if i.vop3_clamp() {
            out.push_str("r=isnan(r)?0.0f:r<0.0f?0.0f:r>1.0f?1.0f:r;");
        }
        write!(
            out,
            "result|={}<<{}u;}}",
            if n.ends_with("f16") {
                "uint(as_type<ushort>(half(r)))"
            } else {
                "(r&65535u)"
            },
            h * 16
        )
        .unwrap();
    }
    write!(
        out,
        "if(enabled && ((s[126+lane/32]>>(lane%32))&1u))v[{}]=result;",
        i.vdst()
    )
    .unwrap();
    Ok(out)
}

fn half_vector(i: &Inst, n: &str, active: &str) -> Result<String, Unsupported> {
    let (count, expr) = match n {
        "v_add_f16" => (2, "fa+fb"),
        "v_sub_f16" => (2, "fa-fb"),
        "v_mul_f16" => (2, "fa*fb"),
        "v_min_f16" => (2, "rdna_min(fa,fb)"),
        "v_max_f16" => (2, "rdna_max(fa,fb)"),
        "v_min3_f16" => (3, "rdna_min(rdna_min(fa,fb),fc)"),
        "v_max3_f16" => (3, "rdna_max(rdna_max(fa,fb),fc)"),
        "v_med3_f16" => (
            3,
            "(isnan(fa)||isnan(fb)||isnan(fc))?rdna_min(rdna_min(fa,fb),fc):rdna_max(rdna_min(fa,fb),rdna_min(rdna_max(fa,fb),fc))",
        ),
        "v_fma_f16" => (3, "fma(fa,fb,fc)"),
        "v_rcp_f16" => (1, "1.0f/fa"),
        "v_sqrt_f16" => (1, "sqrt(fa)"),
        "v_cvt_f16_u16" => (1, "static_cast<float>(a)"),
        "v_cvt_u16_f16" => (1, "isnan(fa)?0u:uint(clamp(fa,0.0f,65535.0f))"),
        "v_add_u16" => (2, "a+b"),
        "v_sub_u16" => (2, "a-b"),
        "v_mul_lo_u16" => (2, "a*b"),
        "v_lshlrev_b16" => (2, "b<<(a&15)"),
        "v_lshrrev_b16" => (2, "b>>(a&15)"),
        "v_ashrrev_i16" => (2, "int(short(b))>>(a&15)"),
        "v_max_i16" => (2, "max(short(a),short(b))"),
        "v_min_i16" => (2, "min(short(a),short(b))"),
        "v_max_u16" => (2, "max(a,b)"),
        "v_min_u16" => (2, "min(a,b)"),
        "v_med3_i16" => (
            3,
            "min(max(short(a),short(b)),max(min(short(a),short(b)),short(c)))",
        ),
        "v_mad_u16" => (3, "a*b+c"),
        "v_pack_b32_f16" => (2, "a|(b<<16)"),
        _ => return Err(unsupported(i)),
    };
    let mut out = String::new();
    let sel = if i.enc == Enc::Vop3 {
        i.vop3_opsel()
    } else {
        0
    };
    for (k, key) in ["a", "b", "c"].into_iter().take(count).enumerate() {
        let op = i.src(k);
        let raw = if (240..=248).contains(&op) {
            format!(
                "{}u",
                [
                    0x3800, 0xb800, 0x3c00, 0xbc00, 0x4000, 0xc000, 0x4400, 0xc400, 0x3118
                ][(op - 240) as usize]
            )
        } else {
            operand(i, op)
        };
        write!(
            out,
            "uint {key}=({raw}>>{}u)&65535u; float f{key}=float(as_type<half>(ushort({key})));",
            16 * ((sel >> k) & 1)
        )
        .unwrap();
        if i.enc == Enc::Vop3 && i.vop3_abs() >> k & 1 != 0 {
            write!(out, "f{key}=fabs(f{key});").unwrap();
        }
        if i.enc == Enc::Vop3 && i.vop3_neg() >> k & 1 != 0 {
            write!(out, "f{key}=-f{key};").unwrap();
        }
    }
    let d = i.vdst();
    if n == "v_pack_b32_f16" {
        write!(out, "if({active})v[{d}]={expr};").unwrap();
    } else {
        let result = if n.ends_with("_f16") && !n.starts_with("v_cvt_u16") || n == "v_cvt_f16_u16" {
            format!("uint(as_type<ushort>(half({expr})))")
        } else {
            format!("uint({expr})&65535u")
        };
        let shift = 16 * ((sel >> 3) & 1);
        write!(
            out,
            "if({active})v[{d}]=(v[{d}]&~(65535u<<{shift}))|(({result})<<{shift});"
        )
        .unwrap();
    }
    Ok(out)
}

fn scratch(i: &Inst, n: &str, active: &str, indirect: bool) -> Result<String, Unsupported> {
    let words = rdna::translate::SCRATCH_DWORDS;
    let sa = i.flat_saddr();
    let base = if sa < 125 {
        format!("s[{sa}]")
    } else {
        format!("v[{}]", i.flat_addr())
    };
    let mem = if indirect {
        "thread uint* mem=lane_scratch;".into()
    } else {
        format!("device uint* mem=scratch+grid_index*{words}u;")
    };
    let mut out = format!(
        "if({active}) {{ uint a={base}+uint({}); uint word=a>>2, sh=(a&3)*8; {mem}",
        i.flat_offset()
    );
    let load = n.contains("_load_");
    let d = if load { i.vdst() } else { i.flat_data() };
    let kind = n
        .split_once(if load { "_load_" } else { "_store_" })
        .ok_or_else(|| unsupported(i))?
        .1;
    let count = match kind {
        "dword" => 1,
        "dwordx2" => 2,
        "dwordx3" => 3,
        "dwordx4" => 4,
        _ => 0,
    };
    if count > 0 {
        for k in 0..count {
            if load {
                write!(out, "v[{}]=word+{k}u<{words}u?mem[word+{k}u]:0u;", d + k).unwrap();
            } else {
                write!(out, "if(word+{k}u<{words}u)mem[word+{k}u]=v[{}];", d + k).unwrap();
            }
        }
    } else {
        let width = if kind.contains("byte") {
            8
        } else if kind.contains("short") {
            16
        } else {
            return Err(unsupported(i));
        };
        let mask = (1u32 << width) - 1;
        let hi = kind.ends_with("_hi");
        if load {
            write!(out, "uint x=word<{words}u?(mem[word]>>sh)&{mask}u:0u;").unwrap();
            if kind.starts_with('s') && !kind.starts_with("short") {
                write!(out, "x=uint(int(x<<{})>>{});", 32 - width, 32 - width).unwrap();
            }
            if kind.contains("_d16") {
                let shift = if hi { 16 } else { 0 };
                write!(
                    out,
                    "v[{d}]=(v[{d}]&~(65535u<<{shift}))|((x&65535u)<<{shift});"
                )
                .unwrap();
            } else {
                write!(out, "v[{d}]=x;").unwrap();
            }
        } else {
            let shift = if hi { 16 } else { 0 };
            write!(out,"if(word<{words}u)mem[word]=(mem[word]&~({mask}u<<sh))|(((v[{d}]>>{shift})&{mask}u)<<sh);").unwrap();
        }
    }
    out.push('}');
    Ok(out)
}

fn formatted_buffer(i: &Inst, n: &str, r: u16, d: u16) -> Result<String, Unsupported> {
    use rdna::format::Num;
    let load = n.contains("_load_");
    let count = match n.rsplit('_').next() {
        Some("x") => 1,
        Some("xy") => 2,
        Some("xyz") => 3,
        Some("xyzw") => 4,
        _ => return Err(unsupported(i)),
    };
    let d16 = n.contains("_d16_");
    let high = n.contains("_d16_hi_");
    let typed = i.enc == Enc::Mtbuf;
    if !typed {
        return Ok(buffer_format::emit(load, count as u16, d16, high, r, d));
    }
    if !(1..=77).contains(&i.mtbuf_format()) {
        return Err(unsupported(i));
    }
    let mut out = format!("switch({}u){{", i.mtbuf_format());
    for id in 1..=77 {
        if id != i.mtbuf_format() as u16 {
            continue;
        }
        let Some(f) = rdna::format::gfx10(id) else {
            continue;
        };
        write!(out,"case {id}: {{ bool ok=within(s[{}],stride,s[{}],idx,off,soff,{}u); uint vals[4]={{0,0,0,{}}};",r+3,r+2,f.bytes(),if f.num.is_float(){0x3f800000}else{1}).unwrap();
        let mut bit = 0;
        for (k, w) in f.bits.into_iter().enumerate().take_while(|(_, w)| *w != 0) {
            let mask = (1u64 << w) - 1;
            let shift = bit % 32;
            let word = bit / 32;
            if shift == 0 && !load {
                write!(out, "uint raw{word}=0u;").unwrap();
            }
            if load {
                write!(
                    out,
                    "uint x{k}=ok?read_component(regions,addr,{bit}u,{w}u):0u;"
                )
                .unwrap();
                let x = format!("x{k}");
                let signed = format!("(int({x}<<{})>>{})", 32 - w, 32 - w);
                let expr = match f.num {
                    Num::Uint => x,
                    Num::Sint => format!("uint({signed})"),
                    Num::Unorm | Num::Srgb => format!("as_type<uint>(float({x})/{mask}.0f)"),
                    Num::Snorm => {
                        format!("as_type<uint>(max(-1.0f,float({signed})/{}.0f))", mask / 2)
                    }
                    Num::Uscaled => format!("as_type<uint>(float({x}))"),
                    Num::Sscaled => format!("as_type<uint>(float({signed}))"),
                    Num::Float if w == 16 => {
                        format!("as_type<uint>(float(as_type<half>(ushort({x}))))")
                    }
                    Num::Float if w == 10 || w == 11 => format!(
                        "as_type<uint>(float(as_type<half>(ushort({x}<<{}))))",
                        15 - w
                    ),
                    Num::Float => x,
                };
                write!(out, "vals[{k}]=ok?{expr}:0u;").unwrap();
            } else {
                let x = if k >= count {
                    "0u".into()
                } else if d16 {
                    let shift = if high || k % 2 == 1 { 16 } else { 0 };
                    let half = format!("ushort(v[{}]>>{shift})", d + (k / 2) as u16);
                    if f.num.is_float() {
                        format!("as_type<uint>(float(as_type<half>({half})))")
                    } else if f.num == Num::Sint {
                        format!("uint(int(short({half})))")
                    } else {
                        format!("uint({half})")
                    }
                } else {
                    format!("v[{}]", d + k as u16)
                };
                let fx = format!("as_type<float>({x})");
                let expr = match f.num {
                    Num::Uint => format!("min({x},{mask}u)"),
                    Num::Sint if w < 32 => {
                        format!("uint(clamp(int({x}),-{},{}))", mask / 2 + 1, mask / 2)
                    }
                    Num::Unorm | Num::Srgb | Num::Uscaled => {
                        format!("isnan({fx})?0u:uint(rint(clamp({fx},0.0f,1.0f)*{mask}.0f))")
                    }
                    Num::Snorm | Num::Sscaled => format!(
                        "isnan({fx})?0u:uint(int(rint(clamp({fx},-1.0f,1.0f)*{}.0f)))",
                        mask / 2
                    ),
                    Num::Float if w == 16 => format!("uint(as_type<ushort>(half({fx})))"),
                    _ => x,
                };
                write!(out, "raw{word}|=(({expr})&{mask}u)<<{shift};").unwrap();
            }
            bit += u32::from(w);
            if !load && (bit % 32 == 0 || k + 1 == f.components()) {
                write!(
                    out,
                    "if(ok)store_word(regions,addr+{}u,raw{word},{}u);",
                    word * 4,
                    ((bit - word * 32) + 7) / 8
                )
                .unwrap();
            }
        }
        if load {
            for k in 0..count {
                let value = format!("ok?vals[{k}]:0u");
                if d16 {
                    let reg = d + (k / 2) as u16;
                    let shift = if high || k % 2 == 1 { 16 } else { 0 };
                    let half = if f.num.is_float() {
                        format!("uint(as_type<ushort>(half(as_type<float>({value}))))")
                    } else {
                        format!("({value})&65535u")
                    };
                    write!(
                        out,
                        "v[{reg}]=(v[{reg}]&~(65535u<<{shift}))|(({half})<<{shift});"
                    )
                    .unwrap();
                } else {
                    write!(out, "v[{}]={value};", d + k as u16).unwrap();
                }
            }
        }
        out.push_str("break; }");
    }
    out.push_str("default:");
    if load {
        for k in 0..count {
            if d16 {
                let shift = if high || k % 2 == 1 { 16 } else { 0 };
                write!(out, "v[{}]&=~(65535u<<{shift});", d + (k / 2) as u16).unwrap();
            } else {
                write!(out, "v[{}]=0u;", d + k as u16).unwrap();
            }
        }
    }
    out.push_str("break; }");
    Ok(out)
}
