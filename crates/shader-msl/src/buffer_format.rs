//! Shared implementations for dynamically formatted MUBUF accesses.
use super::*;
use rdna::format::Num;

pub(super) fn needed(program: &[Inst]) -> bool {
    program
        .iter()
        .any(|i| i.enc == Enc::Mubuf && i.base_name().is_some_and(|n| n.contains("_format_")))
}

pub(super) fn declare(source: &mut String) {
    source.push_str(r#"
enum BufferNum : uint { BufUnorm, BufSnorm, BufUscaled, BufSscaled, BufUint, BufSint, BufFloat, BufSrgb };
struct BufferFormat { uint4 bits; uint num, bytes; };
constant BufferFormat buffer_formats[78] = {
"#);
    for id in 0..=77 {
        if let Some(f) = rdna::format::gfx10(id) {
            let n = match f.num {
                Num::Unorm => "BufUnorm",
                Num::Snorm => "BufSnorm",
                Num::Uscaled => "BufUscaled",
                Num::Sscaled => "BufSscaled",
                Num::Uint => "BufUint",
                Num::Sint => "BufSint",
                Num::Float => "BufFloat",
                Num::Srgb => "BufSrgb",
            };
            let [x, y, z, w] = f.bits;
            writeln!(source, "{{uint4({x},{y},{z},{w}),{n},{}}},", f.bytes()).unwrap();
        } else {
            source.push_str("{uint4(0),BufUint,0},\n");
        }
    }
    source.push_str(r#"};
uint width_mask(uint width) { return width==32 ? ~0u : (1u<<width)-1u; }
int signed_component(uint x,uint width) { return int(x<<(32-width))>>(32-width); }
bool buffer_float(uint num) { return num!=BufUint && num!=BufSint; }
uint unpack_component(uint x,uint width,uint num) {
    uint mask=width_mask(width);
    int sx=signed_component(x,width);
    switch(num) {
    case BufUint: return x;
    case BufSint: return uint(sx);
    case BufUnorm: case BufSrgb: return as_type<uint>(float(x)/float(mask));
    case BufSnorm: return as_type<uint>(max(-1.0f,float(sx)/float(mask/2)));
    case BufUscaled: return as_type<uint>(float(x));
    case BufSscaled: return as_type<uint>(float(sx));
    default:
        if(width==16) return as_type<uint>(float(as_type<half>(ushort(x))));
        if(width==10||width==11) return as_type<uint>(float(as_type<half>(ushort(x<<(15-width)))));
        return x;
    }
}
uint pack_component(uint x,uint width,uint num) {
    uint mask=width_mask(width);
    float f=as_type<float>(x);
    switch(num) {
    case BufUint: return min(x,mask);
    case BufSint: return width<32?uint(clamp(int(x),-int(mask/2)-1,int(mask/2))):x;
    case BufUnorm: case BufSrgb: case BufUscaled: return isnan(f)?0u:uint(rint(clamp(f,0.0f,1.0f)*float(mask)));
    case BufSnorm: case BufSscaled: return isnan(f)?0u:uint(int(rint(clamp(f,-1.0f,1.0f)*float(mask/2))));
    default: return width==16?uint(as_type<ushort>(half(f))):x;
    }
}
uint4 load_buffer_format(constant RegionTable* regions,ulong addr,uint desc,uint stride,uint records,uint idx,ulong off,uint soff,bool d16) {
    uint id=(desc>>12)&127u;
    if(id>=78) return uint4(0);
    BufferFormat fmt=buffer_formats[id];
    if(!fmt.bytes) return uint4(0);
    bool ok=within(desc,stride,records,idx,off,soff,fmt.bytes);
    bool floating=buffer_float(fmt.num);
    uint one=floating?0x3f800000u:1u;
    uint4 vals=uint4(0,0,0,one);
    uint bit=0;
    for(uint k=0;k<4;k++) {
        uint w=fmt.bits[k]; if(!w) break;
        vals[k]=ok?unpack_component(read_component(regions,addr,bit,w),w,fmt.num):0u;
        bit+=w;
    }
    uint4 out=uint4(0);
    for(uint k=0;k<4;k++) {
        uint sel=(desc>>(k*3))&7u;
        uint x=sel>=4?vals[sel-4]:sel==1?one:0u;
        out[k]=d16?(floating?uint(as_type<ushort>(half(as_type<float>(x)))):x&65535u):x;
    }
    return out;
}
void store_buffer_format(constant RegionTable* regions,ulong addr,uint desc,uint stride,uint records,uint idx,ulong off,uint soff,uint4 data,bool d16) {
    uint id=(desc>>12)&127u;
    if(id>=78) return;
    BufferFormat fmt=buffer_formats[id];
    if(!fmt.bytes || !within(desc,stride,records,idx,off,soff,fmt.bytes)) return;
    uint bit=0,raw=0;
    for(uint k=0;k<4;k++) {
        uint w=fmt.bits[k]; if(!w) break;
        uint x=data[k];
        if(d16) {
            if(buffer_float(fmt.num)) x=as_type<uint>(float(as_type<half>(ushort(x))));
            else if(fmt.num==BufSint) x=uint(int(short(x)));
        }
        uint word=bit/32,shift=bit%32;
        if(!shift) raw=0;
        raw|=(pack_component(x,w,fmt.num)&width_mask(w))<<shift;
        bit+=w;
        if(bit%32==0 || k==3 || fmt.bits[k+1]==0) store_word(regions,addr+word*4,raw,(bit-word*32+7)/8);
    }
}
"#);
}

pub(super) fn emit(load: bool, count: u16, d16: bool, high: bool, r: u16, d: u16) -> String {
    let args = format!("regions,addr,s[{}],stride,s[{}],idx,off,soff", r + 3, r + 2);
    let mut out = String::new();
    if load {
        writeln!(out, "uint4 vals=load_buffer_format({args},{d16});").unwrap();
        for k in 0..count {
            if d16 {
                let reg = d + k / 2;
                let shift = if high || k % 2 == 1 { 16 } else { 0 };
                writeln!(
                    out,
                    "v[{reg}]=(v[{reg}]&~(65535u<<{shift}))|(vals[{k}]<<{shift});"
                )
                .unwrap();
            } else {
                writeln!(out, "v[{}]=vals[{k}];", d + k).unwrap();
            }
        }
    } else {
        out.push_str("uint4 vals=uint4(0);");
        for k in 0..count {
            if d16 {
                let reg = d + k / 2;
                let shift = if high || k % 2 == 1 { 16 } else { 0 };
                writeln!(out, "vals[{k}]=(v[{reg}]>>{shift})&65535u;").unwrap();
            } else {
                writeln!(out, "vals[{k}]=v[{}];", d + k).unwrap();
            }
        }
        writeln!(out, "store_buffer_format({args},vals,{d16});").unwrap();
    }
    out
}
