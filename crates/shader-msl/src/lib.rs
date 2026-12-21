//! Compute shader translation for wave32 Metal SIMD groups.
use rdna::{Enc, Ext, Inst};
use std::fmt::{self, Write};

#[derive(Debug)]
pub struct Msl {
    pub source: String,
    pub entry: &'static str,
    /// Required SIMD width. Dispatch a whole number of these lanes.
    pub simd_width: u32,
    pub lds_bytes: u32,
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
struct Region { ulong base; ulong size; };
uint load_word(device uchar* a, device uchar* b, constant Region* r, ulong addr) {
    device uchar* p = nullptr;
    if (addr >= r[0].base && addr-r[0].base <= r[0].size && r[0].size-(addr-r[0].base)>=4) p=a+(addr-r[0].base);
    else if (addr >= r[1].base && addr-r[1].base <= r[1].size && r[1].size-(addr-r[1].base)>=4) p=b+(addr-r[1].base);
    if (!p) return 0;
    return uint(p[0]) | uint(p[1])<<8 | uint(p[2])<<16 | uint(p[3])<<24;
}
void store_word(device uchar* a, device uchar* b, constant Region* r, ulong addr, uint x, uint width) {
    device uchar* p = nullptr;
    if (addr >= r[0].base && addr-r[0].base <= r[0].size && r[0].size-(addr-r[0].base)>=width) p=a+(addr-r[0].base);
    else if (addr >= r[1].base && addr-r[1].base <= r[1].size && r[1].size-(addr-r[1].base)>=width) p=b+(addr-r[1].base);
    if (p) for (uint k=0;k<width;k++) p[k]=uchar(x>>(8*k));
}
uint atomic_add_word(device uchar* a,device uchar* b,constant Region* r,ulong addr,uint x) {
    device uchar* p=nullptr;
    if ((addr&3ul)!=0) return 0;
    if (addr>=r[0].base && addr-r[0].base<=r[0].size && r[0].size-(addr-r[0].base)>=4) p=a+(addr-r[0].base);
    else if (addr>=r[1].base && addr-r[1].base<=r[1].size && r[1].size-(addr-r[1].base)>=4) p=b+(addr-r[1].base);
    return p ? atomic_fetch_add_explicit((device atomic_uint*)p,x,memory_order_relaxed) : 0u;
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
float rdna_min(float a,float b) {if(isnan(a))return b;if(isnan(b))return a;if(a==b)return signbit(a)?a:b;return min(a,b);}
float rdna_max(float a,float b) {if(isnan(a))return b;if(isnan(b))return a;if(a==b)return signbit(a)?b:a;return max(a,b);}
uint ballot(bool p) { return uint((ulong)(simd_vote::vote_t)simd_ballot(p)); }
"#;

pub fn translate_compute(
    code: &[u32],
    user_sgprs: u16,
    lds_bytes: u32,
    wave64: bool,
) -> Result<Msl, Unsupported> {
    if wave64 {
        return Err(Unsupported {
            feature: "wave64".into(),
            pc: None,
        });
    }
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
    let mut source = String::from(PRELUDE);
    writeln!(source, "kernel void rdna_main(device uchar* input [[buffer(0)]], device uchar* output [[buffer(1)]], constant uint* user [[buffer(2)]], constant Region* regions [[buffer(3)]], uint3 tid3 [[thread_position_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint3 group_size [[threads_per_threadgroup]]) {{").unwrap();
    writeln!(source, "uint tid=tid3.x; uint s[128]={{0}}, v[256]={{0}}; bool scc=false; s[126]=ballot(true); v[0]=tid; for(uint j=0;j<{user_sgprs};j++) s[j]=user[j];").unwrap();
    writeln!(source, "threadgroup uchar lds[{}]; for(uint j=tid;j<{};j+=group_size.x) lds[j]=0; threadgroup_barrier(mem_flags::mem_threadgroup);", lds_bytes.max(4), lds_bytes.max(4)).unwrap();
    let dispatcher = program
        .iter()
        .any(|i| i.branch_target().is_some() || rdna::pcflow::is_pc_op(i));
    if dispatcher {
        source.push_str("uint pc=0; while(true) { switch(pc) {\n");
    }
    for i in &program {
        if dispatcher {
            writeln!(source, "case {}: {{", i.pc).unwrap();
        } else {
            source.push_str("{\n");
        }
        if dispatcher {
            writeln!(source, "pc={}u;", i.pc + 4 * i.len as u32).unwrap();
        }
        let body = instruction(i, lds_bytes.max(4))?;
        if body.contains("invalid_operand_") {
            return Err(unsupported(i));
        }
        source.push_str(&body);
        if dispatcher {
            source.push_str("\nbreak; }\n");
        } else {
            source.push_str("\n}\n");
        }
    }
    if dispatcher {
        source.push_str("default: return; } }\n");
    }
    source.push_str("}\n");
    Ok(Msl {
        source,
        entry: "rdna_main",
        simd_width: 32,
        lds_bytes,
    })
}

fn instruction(i: &Inst, lds: u32) -> Result<String, Unsupported> {
    let n = i.base_name().ok_or_else(|| unsupported(i))?;
    if i.ext != Ext::None {
        return Err(unsupported(i));
    }
    let op = |o| operand(i, o);
    let d = i.vdst();
    let active = "((s[126]>>lane)&1u)";
    let body = match i.enc {
        Enc::Sopp => match n {
            "s_endpgm" | "s_endpgm_saved" => "return;".into(),
            "s_waitcnt" | "s_nop" | "s_clause" | "s_code_end" => String::new(),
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
                format!("if ({cond}) pc={target}u;")
            }
        },
        Enc::Sop1 | Enc::Sop2 | Enc::Sopc | Enc::Sopk => return scalar(i, n),
        Enc::Mubuf => {
            let (load, suffix) = if let Some(s) = n.strip_prefix("buffer_load_dword") {
                (true, s)
            } else if let Some(s) = n.strip_prefix("buffer_store_dword") {
                (false, s)
            } else if matches!(
                n,
                "buffer_store_byte" | "buffer_store_short" | "buffer_atomic_add"
            ) {
                (false, "")
            } else {
                return Err(unsupported(i));
            };
            let width = match n {
                "buffer_store_byte" => 1,
                "buffer_store_short" => 2,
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
            for k in 0..count {
                let ok = format!(
                    "within(s[{}],stride,s[{}],idx,off+{}u,soff,{width}u)",
                    r + 3,
                    r + 2,
                    k * 4
                );
                let reg = d + k;
                let addr = format!("addr+{}u", k * 4);
                if n == "buffer_atomic_add" {
                    let call = format!("atomic_add_word(input,output,regions,{addr},v[{reg}])");
                    if i.glc() {
                        write!(s, "v[{reg}]={ok}?{call}:0u;").unwrap();
                    } else {
                        write!(s, "if({ok}) {call};").unwrap();
                    }
                } else if load {
                    write!(
                        s,
                        "v[{reg}]={ok}?load_word(input,output,regions,{addr}):0u;"
                    )
                    .unwrap();
                } else {
                    write!(
                        s,
                        "if({ok}) store_word(input,output,regions,{addr},v[{reg}],{width}u);"
                    )
                    .unwrap();
                }
            }
            s.push('}');
            s
        }
        Enc::Vop1 | Enc::Vop2 | Enc::Vop3 | Enc::Vopc => return vector(i, n),
        Enc::Vop3p => return packed(i, n),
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
                        "off+{}ul<=limit?load_word(input,output,regions,base+off+{}ul):0u",
                        4 * k + 4,
                        4 * k
                    )
                } else {
                    format!("load_word(input,output,regions,base+off+{}ul)", 4 * k)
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
                    "uint from={index}; uint value=simd_shuffle(v[{src}],ushort(from)); if({active}) v[{d}]=((s[126]>>from)&1u)?value:0u;"
                )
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
                s.push_str("simdgroup_barrier(mem_flags::mem_threadgroup);");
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
                    "s_cmov_b32" | "s_cmov_b64" => format!("if(scc){{{}}}", put("a", "")),
                    "s_not_b32" | "s_not_b64" => put("~a", "r!=0"),
                    "s_brev_b32" | "s_brev_b64" => put("reverse_bits(a)", ""),
                    "s_bcnt1_i32_b32" | "s_bcnt1_i32_b64" => put("popcount(a)", "r!=0"),
                    "s_bcnt0_i32_b32" | "s_bcnt0_i32_b64" => put("popcount(~a)", "r!=0"),
                    "s_ff1_i32_b32" => put("a?ctz(a):~0u", ""),
                    "s_ff0_i32_b32" => put("~a?ctz(~a):~0u", ""),
                    "s_flbit_i32_b32" => put("a?clz(a):~0u", ""),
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
                    "s_mul_i32" => put("a*b", ""),
                    "s_mul_hi_u32" => put("uint((ulong(a)*b)>>32)", ""),
                    "s_min_u32" => put("min(a,b)", "a<b"),
                    "s_max_u32" => put("max(a,b)", "a>b"),
                    "s_min_i32" => put("uint(min(int(a),int(b)))", "int(a)<int(b)"),
                    "s_max_i32" => put("uint(max(int(a),int(b)))", "int(a)>int(b)"),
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

fn vector(i: &Inst, n: &str) -> Result<String, Unsupported> {
    let d = i.vdst();
    let active = "((s[126]>>lane)&1u)";
    let v3 = i.enc == Enc::Vop3;
    let clamp = v3 && i.vop3_clamp();
    let abs = if v3 && !i.is_vop3b() { i.vop3_abs() } else { 0 };
    let neg = if v3 { i.vop3_neg() } else { 0 };
    let omod = if v3 { i.vop3_omod() } else { 0 };
    let src = |k| operand(i, i.src(k));
    let args = |count: usize| {
        (0..count)
            .map(|k| format!("uint {}={};", ["a", "b", "c"][k], src(k)))
            .collect::<String>()
    };
    if v3 && !i.is_vop3b() && i.vop3_opsel() != 0 {
        return Err(unsupported(i));
    }
    if let Some(rest) = n
        .strip_prefix("v_cmpx_")
        .or_else(|| n.strip_prefix("v_cmp_"))
    {
        let (c, t) = rest.rsplit_once('_').ok_or_else(|| unsupported(i))?;
        let (a, b) = match t {
            "f32" => ("fa", "fb"),
            "i32" => ("int(a)", "int(b)"),
            "u32" => ("a", "b"),
            _ => return Err(unsupported(i)),
        };
        let mut prefix = args(2);
        if t == "f32" {
            prefix += &float_args(2, abs, neg);
        }
        let condition = cmp(c, a, b, t == "f32").ok_or_else(|| unsupported(i))?;
        let dest = if n.starts_with("v_cmpx_") {
            126
        } else if v3 {
            d
        } else {
            106
        };
        return Ok(format!(
            "{prefix} uint mask=ballot({active} && ({condition})); {}",
            if dest == 125 {
                String::new()
            } else {
                if n.starts_with("v_cmpx_") {
                    format!("s[{dest}]=mask;s[127]=0u;")
                } else {
                    format!("s[{dest}]=mask;")
                }
            }
        ));
    }
    match n {
        "v_nop" | "v_pipeflush" => return Ok(String::new()),
        "v_readfirstlane_b32" | "v_readlane_b32" => {
            let lane = if n == "v_readfirstlane_b32" {
                "s[126]?ctz(s[126]):0u".into()
            } else {
                format!("{}&31u", src(1))
            };
            return Ok(format!(
                "uint result=simd_shuffle({},ushort({lane})); {}",
                src(0),
                if d == 125 {
                    String::new()
                } else {
                    format!("s[{d}]=result;")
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
        "v_writelane_b32" => return Ok(format!("if(lane==({}&31u))v[{d}]={};", src(1), src(0))),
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
        let cin = if v3 { src(2) } else { "s[106]".into() };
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
            format!("uint cin=({cin}>>lane)&1u;")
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
            format!("s[{dest}]=mask;")
        } else {
            String::new()
        };
        return Ok(format!(
            "{}{setup} ulong r={expr}; bool carry={carry}; uint mask=ballot({active}&&carry); if({active})v[{d}]={out}; {store}",
            args(2)
        ));
    }
    let (count, expr) = match n {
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
        "v_mbcnt_lo_u32_b32" => (2, "popcount(a&((1u<<lane)-1u))+b"),
        "v_mbcnt_hi_u32_b32" => (2, "b"),
        "v_alignbit_b32" => (3, "uint(((ulong(a)<<32)|b)>>(c&31u))"),
        "v_alignbyte_b32" => (3, "uint(((ulong(a)<<32)|b)>>(8u*(c&3u)))"),
        "v_cndmask_b32" => (
            if v3 { 3 } else { 2 },
            if v3 {
                "((c>>lane)&1u)?b:a"
            } else {
                "((s[106]>>lane)&1u)?b:a"
            },
        ),
        "v_add_f32" => (2, "fa+fb"),
        "v_sub_f32" => (2, "fa-fb"),
        "v_subrev_f32" => (2, "fb-fa"),
        "v_mul_f32" => (2, "fa*fb"),
        "v_mul_legacy_f32" => (2, "(fa==0.0f||fb==0.0f)?0.0f:fa*fb"),
        "v_fma_f32" => (3, "fma(fa,fb,fc)"),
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
        "v_cvt_f32_i32" => (1, "float(int(a))"),
        "v_cvt_f32_u32" => (1, "float(a)"),
        _ => return Err(unsupported(i)),
    };
    let mut prefix = args(count);
    let float_result = n.ends_with("_f32") || n.starts_with("v_cvt_f32_");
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
        prefix += &float_args(count, abs, neg);
        write!(
            prefix,
            "float result=({expr})*{};",
            ["1.0f", "2.0f", "4.0f", "0.5f"][omod as usize]
        )
        .unwrap();
        if clamp {
            prefix += "result=isnan(result)?0.0f:result<0.0f?0.0f:result>1.0f?1.0f:result;";
        }
        write!(prefix, "if({active})v[{d}]=as_type<uint>(ftz(result));").unwrap();
    } else {
        write!(prefix, "if({active})v[{d}]=uint({expr});").unwrap();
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
    let expr = match n {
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
        for (k, key) in ["a", "b"].into_iter().enumerate() {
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
            write!(
                out,
                "float {key}={neg}float(as_type<half>(ushort(({raw})>>{shift}u)));"
            )
            .unwrap();
        }
        write!(out, "float r={expr};").unwrap();
        if i.vop3_clamp() {
            out.push_str("r=isnan(r)?0.0f:r<0.0f?0.0f:r>1.0f?1.0f:r;");
        }
        write!(
            out,
            "result|=uint(as_type<ushort>(half(r)))<<{}u;}}",
            h * 16
        )
        .unwrap();
    }
    write!(out, "if((s[126]>>lane)&1u)v[{}]=result;", i.vdst()).unwrap();
    Ok(out)
}
